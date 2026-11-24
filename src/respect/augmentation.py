import math
import warnings

import torch

from .utils import median_filter_1d


class Augmentation(torch.nn.Module):
    """Make the views of each spectrum for contrastive training.

    Each of the ``N_replicas`` augmented copies of a spectrum goes through
    this chain, in this order (each step has an on/off switch):

    1. Random noise: add Gaussian noise that lowers the S/N to no less than
       ``target_snr``.
    2. Random median filter: smooth with a kernel of 1, 3, 5 or 7 pixels.
    3. Random power law: multiply the flux by ``A * (lambda / lambda_min)^alpha``.
    4. Random mask: invalidate several random pieces of the spectrum, with
       optional protection of emission lines.
    5. Random edge trim: invalidate a random span at each end of the valid
       window.

    Then, on all output rows (the original included):

    6. Random phase padding: place the row at a random pixel offset in a grid
       that is ``pad_pixels`` longer, and adjust the redshift so that the
       rest-frame wavelength of every real pixel stays exact.

    "Invalidate" means flux = 0 and error = 0. The model excludes the tokens
    of such pixels from attention.

    Args:
        seq_len: number of pixels of the native wavelength grid.
        N_replicas: number of augmented copies per spectrum.
        wavelength: 1-D tensor of length seq_len, the native observed-frame
            grid. Required for the power law and the emission-line protection.
        grid_log_step: dex per pixel of the log-uniform grid. Required for
            ``edge_trim_max_dex > 0`` and ``pad_pixels > 0``.
        pad_pixels: random phase padding K in pixels (step 6). 0 = off. Must
            agree with ``SpectrumTransformer.pad_pixels``.
        include_original: if True, the un-augmented spectrum is one more view,
            in the first rows of the output.
        if_random_noise: switch of step 1.
        target_snr: the largest added noise brings the spectrum to this S/N.
        p_zero_noise: probability that a copy gets no added noise.
        if_random_median_filter: switch of step 2.
        if_random_power_law: switch of step 3.
        power_law_index_range: (alpha_min, alpha_max). The range is clipped at
            construction so that an amplitude always exists.
        power_law_max_deviation: factor D; the multiplier stays in [1/D, D]
            across the grid.
        if_random_mask: switch of step 4.
        max_mask_fraction: largest total fraction M of a spectrum to mask.
        mask_ratio_gamma: the mask fraction of a copy is ``M * u**gamma`` with
            u ~ U[0, 1]. The mean is M / (gamma + 1): gamma > 1 gives light
            masks, gamma < 1 heavy masks, gamma = 1 is uniform on [0, M].
        p_no_mask: probability that a copy gets no mask.
        max_pieces: the mask of a copy is split into N ~ U{1..max_pieces}
            pieces.
        emission_lines: list of rest-frame emission-line wavelengths. With
            ``p_protect_emission > 0``, pixels within
            +/- ``emission_protect_velocity`` of selected lines are never
            masked. Lines whose windows overlap are merged into one group.
        emission_protect_velocity: half-width of the protected window, km/s.
        p_protect_emission: probability that a copy protects any line.
        max_protected_lines: when a copy protects lines, their number is drawn
            from U{1..min(max_protected_lines, number of groups in the grid)}.
            Default: all lines.
        edge_trim_max_dex: step 5 trims up to
            ``round(edge_trim_max_dex / grid_log_step)`` pixels per edge.
            0 = off.
    """

    def __init__(self, seq_len, N_replicas, wavelength=None, grid_log_step=None,
                 pad_pixels=0, include_original=False,
                 if_random_noise=True, target_snr=3.0, p_zero_noise=0.1,
                 if_random_median_filter=True,
                 if_random_power_law=True,
                 power_law_index_range=(-1.0, 1.0),
                 power_law_max_deviation=2.0,
                 if_random_mask=True,
                 max_mask_fraction=0.9, mask_ratio_gamma=8.0,
                 p_no_mask=0.1, max_pieces=5,
                 emission_lines=None,
                 emission_protect_velocity=3000.0,
                 p_protect_emission=0.0,
                 max_protected_lines=None,
                 edge_trim_max_dex=0.0):
        super().__init__()
        self.seq_len = seq_len
        self.include_original = bool(include_original)
        # Contrastive training needs >= 2 views per spectrum.
        min_replicas = 1 if self.include_original else 2
        if not (isinstance(N_replicas, int) and N_replicas >= min_replicas):
            raise ValueError(
                f"N_replicas must be an integer >= {min_replicas} "
                f"(include_original={self.include_original}); got {N_replicas}.")
        self.N_replicas = N_replicas

        self.if_random_noise = if_random_noise
        self.target_snr = target_snr
        self.p_zero_noise = p_zero_noise
        self.if_random_median_filter = if_random_median_filter
        self.if_random_mask = if_random_mask
        self.max_mask_fraction = float(max_mask_fraction)
        if float(mask_ratio_gamma) <= 0.0:
            raise ValueError(f"mask_ratio_gamma must be > 0 (got {mask_ratio_gamma}).")
        self.mask_ratio_gamma = float(mask_ratio_gamma)
        self.p_no_mask = p_no_mask
        self.max_pieces = max_pieces

        self.if_random_power_law = if_random_power_law
        self.if_protect_emission = bool(emission_lines) and p_protect_emission > 0

        if self.if_random_power_law or self.if_protect_emission:
            if wavelength is None:
                raise ValueError(
                    "wavelength is required for the random power law and for "
                    "the emission-line protection.")
            wave = wavelength.detach().to(torch.float32).flatten()
            if wave.numel() != seq_len:
                raise ValueError(f"wavelength length {wave.numel()} != seq_len {seq_len}.")
            self.register_buffer("wavelength", wave, persistent=False)

        if self.if_random_power_law:
            wave_min = float(self.wavelength.min().item())
            wave_max = float(self.wavelength.max().item())
            self.power_law_wave_min = wave_min
            self.power_law_log_r = math.log(wave_max / wave_min)
            if power_law_max_deviation <= 1.0:
                raise ValueError(
                    f"power_law_max_deviation must be > 1 (got {power_law_max_deviation}).")
            self.power_law_max_deviation = float(power_law_max_deviation)

            # An amplitude exists only for |alpha| <= 2 * log(D) / log(r).
            alpha_feasible = 2.0 * math.log(self.power_law_max_deviation) / self.power_law_log_r
            alpha_lo, alpha_hi = float(power_law_index_range[0]), float(power_law_index_range[1])
            clipped_lo = max(alpha_lo, -alpha_feasible)
            clipped_hi = min(alpha_hi, alpha_feasible)
            if (clipped_lo, clipped_hi) != (alpha_lo, alpha_hi):
                warnings.warn(
                    f"power_law_index_range {(alpha_lo, alpha_hi)} clipped to "
                    f"{(clipped_lo, clipped_hi)} to keep the amplitude range non-empty "
                    f"(max feasible |alpha| = {alpha_feasible:.4f}).")
            self.power_law_index_range = (clipped_lo, clipped_hi)

        if self.if_protect_emission:
            if not (0.0 < p_protect_emission <= 1.0):
                raise ValueError(
                    f"p_protect_emission must be in [0, 1] (got {p_protect_emission}).")
            if emission_protect_velocity <= 0:
                raise ValueError(
                    f"emission_protect_velocity must be > 0 (got {emission_protect_velocity}).")
            lines = torch.as_tensor(list(emission_lines), dtype=torch.float32).flatten()
            self.p_protect_emission = float(p_protect_emission)
            self.emission_v_over_c = float(emission_protect_velocity) / 299792.458
            self.wave_min = float(self.wavelength.min().item())
            self.wave_max = float(self.wavelength.max().item())

            # The overlap of two protection windows does not depend on the
            # redshift (the common (1 + z) factor cancels), so the lines are
            # merged into groups once, in the rest frame.
            group_lo, group_hi = self._merge_lines(lines, self.emission_v_over_c)
            self.register_buffer("group_lo_rest", group_lo, persistent=False)
            self.register_buffer("group_hi_rest", group_hi, persistent=False)
            self.n_groups = int(group_lo.numel())

            n_lines = int(lines.numel())
            if max_protected_lines is None:
                max_protected_lines = n_lines
            if not (1 <= int(max_protected_lines) <= n_lines):
                raise ValueError(
                    f"max_protected_lines must be in [1, {n_lines}] (got {max_protected_lines}).")
            self.max_protected_lines = int(max_protected_lines)

        # Edge trimming and phase padding act through the error == 0 rule, so
        # they must run after random_noise_ (which makes every error > 0).
        if not (isinstance(pad_pixels, int) and pad_pixels >= 0):
            raise ValueError(f"pad_pixels must be a non-negative int (got {pad_pixels}).")
        self.pad_pixels = pad_pixels
        if float(edge_trim_max_dex) < 0.0:
            raise ValueError(f"edge_trim_max_dex must be >= 0 (got {edge_trim_max_dex}).")
        if pad_pixels > 0 or float(edge_trim_max_dex) > 0.0:
            if grid_log_step is None or float(grid_log_step) <= 0.0:
                raise ValueError(
                    "grid_log_step (dex/pixel of the log-uniform grid) is required "
                    "when pad_pixels > 0 or edge_trim_max_dex > 0.")
            self.grid_log_step = float(grid_log_step)
        if float(edge_trim_max_dex) > 0.0:
            self.edge_trim_pixels = int(round(float(edge_trim_max_dex) / self.grid_log_step))
            if self.edge_trim_pixels < 1:
                raise ValueError(
                    f"edge_trim_max_dex={edge_trim_max_dex} rounds to 0 pixels at "
                    f"grid_log_step={self.grid_log_step}; increase it or set it to 0.0.")
        else:
            self.edge_trim_pixels = 0

    def forward(self, x, snr, z):
        """
        Args:
            x: spectra, shape (batch_size, 2, seq_len), channels [flux, error].
            snr: S/N of each spectrum, shape (batch_size,).
            z: redshift of each spectrum, shape (batch_size,).

        Returns:
            (views, z_views). ``views`` has shape
            (n_views * batch_size, 2, seq_len + pad_pixels) with
            n_views = N_replicas (+ 1 with include_original); row
            ``v * batch_size + i`` is view v of spectrum i. ``z_views`` is the
            redshift of each row. With phase padding it is the effective
            redshift of the view (see :meth:`_random_pad`); give exactly this
            tensor to the model.
        """
        x_aug = x.repeat(self.N_replicas, 1, 1)    # (N * batch_size, 2, seq_len)
        snr_aug = snr.repeat(self.N_replicas)
        z_aug = z.repeat(self.N_replicas)

        # The valid window is read from the original x: random_noise_ makes the
        # error of every pixel > 0, the invalid ones included.
        if self.edge_trim_pixels > 0:
            first, last, has_valid = (t.repeat(self.N_replicas)
                                      for t in self._valid_window(x))

        if self.if_random_noise:
            self.random_noise_(x_aug, snr_aug)
        if self.if_random_median_filter:
            x_aug = self.random_median_filter(x_aug)
        if self.if_random_power_law:
            self.random_power_law_(x_aug)
        if self.if_random_mask:
            self.random_mask_(x_aug, z_aug)
        if self.edge_trim_pixels > 0:
            self.random_edge_trim_(x_aug, first, last, has_valid)

        if self.include_original:
            views = torch.cat([x, x_aug], dim=0)
            z_views = torch.cat([z, z_aug], dim=0)
        else:
            views, z_views = x_aug, z_aug

        # Every row, the original included, gets its own offset.
        if self.pad_pixels > 0:
            views, z_views = self._random_pad(views, z_views)
        return views, z_views

    def random_noise_(self, x, snr):
        """Add Gaussian noise of a random level to each spectrum (in place).

        The largest level brings the spectrum from its S/N down to
        ``target_snr``; the level is drawn from U[0, largest], and is zero
        with probability ``p_zero_noise``. The error channel is updated.
        """
        batch_size = x.size(0)
        sigma_orig = x[:, 1].median(dim=1).values
        # sigma_add_max = sigma_orig * sqrt(max(0, (snr / target_snr)^2 - 1))
        snr_ratio_sq = ((snr / self.target_snr) ** 2 - 1.0).clamp(min=0.0)
        sigma_add_max = sigma_orig * torch.sqrt(snr_ratio_sq)

        noise_scale = torch.rand(batch_size, device=x.device) * sigma_add_max
        zero_mask = torch.rand(batch_size, device=x.device) < self.p_zero_noise
        noise_scale[zero_mask] = 0.0

        noise_scale = noise_scale.unsqueeze(1)
        x[:, 0].add_(torch.randn_like(x[:, 0]) * noise_scale)
        x[:, 1] = torch.sqrt(x[:, 1] ** 2 + noise_scale ** 2)

    def random_median_filter(self, x):
        """Median-filter the whole batch with one random kernel size.

        The size is 1, 3, 5 or 7 pixels with probability 0.5, 0.25, 0.15, 0.1.
        The error is divided by sqrt(size).
        """
        choice = int(torch.multinomial(torch.tensor([0.5, 0.25, 0.15, 0.1]), 1).item())
        filter_size = [1, 3, 5, 7][choice]
        if filter_size == 1:
            return x
        x_filtered = median_filter_1d(x, kernel_size=filter_size)
        x_filtered[:, 1] /= math.sqrt(filter_size)
        return x_filtered

    def random_power_law_(self, x):
        """Multiply the flux of each spectrum by a random power law (in place).

        multiplier(lambda) = A * (lambda / lambda_min) ** alpha, where
        alpha ~ U[alpha_min, alpha_max] and A ~ U[A_min(alpha), A_max(alpha)]
        with A_min = r^max(0, -alpha) / D and A_max = D / r^max(0, alpha)
        (r = lambda_max / lambda_min), so the multiplier stays in [1/D, D].
        The error channel is not changed.
        """
        batch_size = x.size(0)
        device = x.device

        alpha_min, alpha_max = self.power_law_index_range
        alpha = torch.rand(batch_size, device=device) * (alpha_max - alpha_min) + alpha_min

        D = self.power_law_max_deviation
        log_r = self.power_law_log_r
        a_min = torch.exp(torch.clamp(-alpha, min=0.0) * log_r) / D
        a_max = D * torch.exp(-torch.clamp(alpha, min=0.0) * log_r)
        amplitude = torch.rand(batch_size, device=device) * (a_max - a_min) + a_min

        ratio = self.wavelength.unsqueeze(0) / self.power_law_wave_min
        x[:, 0].mul_(amplitude.unsqueeze(1) * ratio ** alpha.unsqueeze(1))

    def random_mask_(self, x, z):
        """Invalidate random pieces of each spectrum (in place).

        For each spectrum: with probability ``p_no_mask`` do nothing.
        Otherwise draw the total mask fraction ``max_mask_fraction * u**gamma``
        and a number of pieces N ~ U{1..max_pieces}; split the pixel budget
        into N pieces at N - 1 uniform break points, and place each piece at
        a uniform random start. Pieces can overlap, so the realized fraction
        can be smaller than the budget. Pixels in protected emission-line
        windows are then removed from the mask.
        """
        batch_size = x.size(0)
        device = x.device

        no_mask = torch.rand(batch_size, device=device) < self.p_no_mask
        u = torch.rand(batch_size, device=device) ** self.mask_ratio_gamma
        total_pixels = (u * self.max_mask_fraction * self.seq_len).long()

        active = ~no_mask & (total_pixels > 0)
        tot = total_pixels.unsqueeze(1)                          # (B, 1)
        n_pieces = torch.randint(1, self.max_pieces + 1, (batch_size,), device=device)
        P = self.max_pieces
        # Break points are i.i.d. uniform on {0..total}. The slots beyond the
        # N - 1 real breaks of a row are set to total, which gives pieces of
        # length zero after the sort.
        breaks = (torch.rand(batch_size, P - 1, device=device)
                  * (tot + 1).float()).long()
        breaks = torch.minimum(breaks, tot)
        unused = (torch.arange(P - 1, device=device).unsqueeze(0)
                  >= (n_pieces - 1).unsqueeze(1))
        breaks = torch.where(unused, tot, breaks)
        edges = torch.cat(
            [torch.zeros(batch_size, 1, dtype=torch.long, device=device),
             breaks.sort(dim=1).values, tot], dim=1)
        lengths = edges.diff(dim=1) * active.unsqueeze(1)        # (B, P)
        starts = (torch.rand(batch_size, P, device=device)
                  * (self.seq_len - lengths + 1).float()).long()
        starts = torch.minimum(starts, self.seq_len - lengths)
        idx = torch.arange(self.seq_len, device=device).view(1, 1, -1)
        zero_mask = ((idx >= starts.unsqueeze(2))
                     & (idx < (starts + lengths).unsqueeze(2))).any(dim=1)

        if self.if_protect_emission:
            zero_mask &= ~self._emission_protection_mask(z)

        x[:, 0].masked_fill_(zero_mask, 0.0)
        x[:, 1].masked_fill_(zero_mask, 0.0)

    @staticmethod
    def _merge_lines(lines, v_over_c):
        """Merge lines whose +/- v/c protection windows overlap into groups.

        Two consecutive sorted lines a < b overlap when
        a * (1 + v/c) >= b * (1 - v/c).

        Returns:
            (group_lo, group_hi): the smallest and largest rest-frame
            wavelength of each group, sorted. The observed-frame window of a
            group is [group_lo * (1+z) * (1 - v/c), group_hi * (1+z) * (1 + v/c)].
        """
        sorted_lines = torch.sort(lines)[0].tolist()
        group_lo = [sorted_lines[0]]
        group_hi = [sorted_lines[0]]
        for lam in sorted_lines[1:]:
            if group_hi[-1] * (1.0 + v_over_c) >= lam * (1.0 - v_over_c):
                group_hi[-1] = lam
            else:
                group_lo.append(lam)
                group_hi.append(lam)
        return (torch.tensor(group_lo, dtype=torch.float32),
                torch.tensor(group_hi, dtype=torch.float32))

    def _emission_protection_mask(self, z):
        """(batch_size, seq_len) bool mask of the pixels protected from the mask.

        For each spectrum, a coin with probability ``p_protect_emission``
        decides whether any line is protected. If yes, the number of protected
        line groups is drawn from U{1..min(max_protected_lines, n_in_range)},
        where n_in_range counts the groups whose observed-frame window
        overlaps the grid at the redshift of this spectrum; that many in-range
        groups are picked at random.
        """
        batch_size = z.size(0)
        device = z.device

        protect_coin = torch.rand(batch_size, device=device) < self.p_protect_emission

        # (B, G) observed-frame window of each group
        one_plus_z = (1.0 + z).unsqueeze(1)
        lambda_lo = self.group_lo_rest.unsqueeze(0) * one_plus_z * (1.0 - self.emission_v_over_c)
        lambda_hi = self.group_hi_rest.unsqueeze(0) * one_plus_z * (1.0 + self.emission_v_over_c)

        in_range = (lambda_hi >= self.wave_min) & (lambda_lo <= self.wave_max)
        eff_max = torch.clamp(in_range.sum(dim=1), max=self.max_protected_lines)
        n_protect = (torch.rand(batch_size, device=device) * eff_max).floor().long() + 1
        n_protect = torch.where(eff_max > 0, n_protect, torch.zeros_like(n_protect))

        # Random subset of n_protect in-range groups: rank random keys, with
        # the out-of-range groups at the back.
        keys = torch.rand(batch_size, self.n_groups, device=device)
        keys = keys.masked_fill(~in_range, float('inf'))
        ranks = keys.argsort(dim=1).argsort(dim=1)
        group_selected = (ranks < n_protect.unsqueeze(1)) & protect_coin.unsqueeze(1)

        # (B, G, L): pixels inside the window of each selected group
        wave = self.wavelength.view(1, 1, -1)
        in_window = (wave >= lambda_lo.unsqueeze(-1)) & (wave <= lambda_hi.unsqueeze(-1))
        in_window &= group_selected.unsqueeze(-1)
        return in_window.any(dim=1)

    @staticmethod
    def _valid_window(x):
        """First and last valid pixel (error > 0) of each row of a (B, 2, L) batch.

        Returns (first, last, has_valid), each (B,). A row with no valid pixel
        has first = 0, last = L - 1 and has_valid = False.
        """
        valid = x[:, 1, :] > 0
        has_valid = valid.any(dim=1)
        v = valid.long()
        first = v.argmax(dim=1)
        last = x.size(2) - 1 - v.flip(-1).argmax(dim=1)
        return first, last, has_valid

    def random_edge_trim_(self, x, first, last, has_valid):
        """Invalidate a random span at each end of the valid window (in place).

        Per row, t_blue and t_red are drawn independently from
        U{0..edge_trim_pixels}; the first t_blue and the last t_red pixels of
        the valid window [first, last] are invalidated. The views of one
        spectrum get different trims, so the model cannot use the position of
        the window edges (which depends on the redshift in the rest frame) to
        match them. Must run after random_noise_.
        """
        n_rows, _, L = x.shape
        k = self.edge_trim_pixels
        t_blue = torch.randint(0, k + 1, (n_rows,), device=x.device)
        t_red = torch.randint(0, k + 1, (n_rows,), device=x.device)
        idx = torch.arange(L, device=x.device).unsqueeze(0)      # (1, L)
        fb = first.unsqueeze(1)
        lb = last.unsqueeze(1)
        trim = ((idx >= fb) & (idx < fb + t_blue.unsqueeze(1))) | \
               ((idx <= lb) & (idx > lb - t_red.unsqueeze(1)))
        trim &= has_valid.unsqueeze(1)
        x[:, 0].masked_fill_(trim, 0.0)
        x[:, 1].masked_fill_(trim, 0.0)

    def _random_pad(self, x, z):
        """Place each row at a random offset inside the extended grid.

        Input (n_rows, 2, L) -> output (n_rows, 2, L + K), K = pad_pixels.
        The content of row i goes to the pixels [k_i, k_i + L) with
        k_i ~ U{0..K}; all other pixels are invalid. The model grid has K
        extra log-steps on the blue side, so the wavelength labels of the
        content are off by the factor 10^((k - K) * grid_log_step). The
        returned effective redshift

            1 + z_eff = (1 + z) * 10^((k - K) * grid_log_step)

        cancels this factor: the rest-frame wavelength that the positional
        encoding computes is exact for every real pixel. k = K is the
        placement with the native labels and z_eff = z.
        """
        n_rows, _, L = x.shape
        K = self.pad_pixels
        k = torch.randint(0, K + 1, (n_rows,), device=x.device)
        j = torch.arange(L + K, device=x.device).unsqueeze(0)    # (1, L + K)
        src = (j - k.unsqueeze(1)).clamp(0, L - 1)               # (n_rows, L + K)
        out = torch.gather(x, 2, src.unsqueeze(1).expand(-1, 2, -1))
        inside = (j >= k.unsqueeze(1)) & (j < (k + L).unsqueeze(1))
        out.masked_fill_(~inside.unsqueeze(1), 0.0)
        factor = torch.pow(
            torch.tensor(10.0, dtype=torch.float64, device=x.device),
            (k - K).to(torch.float64) * self.grid_log_step)
        z_eff = ((1.0 + z.to(torch.float64)) * factor - 1.0).to(z.dtype)
        return out, z_eff
