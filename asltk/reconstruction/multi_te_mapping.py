import warnings
from multiprocessing import Array, Pool, cpu_count

import numpy as np
import SimpleITK as sitk
from rich import print
from rich.progress import Progress

from asltk.asldata import ASLData
from asltk.aux_methods import _apply_smoothing_to_maps, _check_mask_values
from asltk.models.signal_dynamic import asl_model_multi_te
from asltk.mri_parameters import MRIParameters
from asltk.reconstruction import CBFMapping
from asltk.utils.io import ImageIO, clone_image

# Global variables to assist multi cpu threading
cbf_map = None
att_map = None
brain_mask = None
asl_data = None
ld_arr = None
pld_arr = None
te_arr = None
tblgm_map = None
t2bl = None
t2gm = None


class MultiTE_ASLMapping(MRIParameters):
    def __init__(self, asl_data: ASLData) -> None:
        """Multi-Echo ASL mapping constructor for T1 tissue relaxometry.

        MultiTE_ASLMapping enables advanced ASL analysis by incorporating multiple
        echo times (TE) to estimate tissue-specific T1 relaxation times. This
        provides better characterization of blood vs. tissue compartments and
        improved CBF quantification.

        The class requires ASL data acquired with multiple echo times and performs:
        - Basic CBF and ATT mapping (via CBFMapping)
        - T1 relaxometry for blood-grey matter differentiation
        - Multi-TE model fitting for enhanced tissue characterization

        Notes:
            The ASLData object must contain `te_values` - a list of echo times
            used during ASL acquisition. These TE values are critical for the
            multi-echo model fitting and T1 estimation.

        Examples:
            Basic multi-TE ASL mapping setup:
            >>> from asltk.asldata import ASLData
            >>> from asltk.reconstruction import MultiTE_ASLMapping
            >>> # Create ASL data with multi-TE parameters
            >>> asl_data = ASLData(
            ...     pcasl='./tests/files/pcasl_mte.nii.gz',
            ...     m0='./tests/files/m0.nii.gz',
            ...     te_values=[13.2, 25.7, 50.4],  # Multiple echo times
            ...     ld_values=[1.8, 1.8, 1.8],
            ...     pld_values=[0.8, 1.8, 2.8]
            ... )
            >>> mte_mapper = MultiTE_ASLMapping(asl_data)
            >>> # Access default MRI parameters
            >>> mte_mapper.get_constant('T1csf')
            1400.0

            Custom MRI parameters for specific field strength:
            >>> # Adjust T1 values for 3T scanner
            >>> mte_mapper.set_constant(1600.0, 'T1csf')  # CSF T1 at 3T
            >>> mte_mapper.get_constant('T1csf')
            1600.0
            >>> # Verify default parameters unchanged for other objects
            >>> from asltk.mri_parameters import MRIParameters
            >>> default_param = MRIParameters()
            >>> default_param.get_constant('T1csf')
            1400.0

        Args:
            asl_data (ASLData): The ASL data object containing multi-TE acquisition.
                Must include te_values, ld_values, and pld_values.

        Raises:
            ValueError: If ASLData object lacks required TE values for multi-echo analysis.

        See Also:
            CBFMapping: For basic CBF/ATT mapping without multi-TE analysis
            MultiDW_ASLMapping: For diffusion-weighted ASL analysis
        """
        super().__init__()
        self._asl_data = asl_data
        self._basic_maps = CBFMapping(asl_data)
        if self._asl_data.get_te() is None:
            raise ValueError(
                'ASLData is incomplete. MultiTE_ASLMapping need a list of TE values.'
            )

        self._brain_mask = np.ones(self._asl_data('m0').get_as_numpy().shape)
        self._cbf_map = np.zeros(self._asl_data('m0').get_as_numpy().shape)
        self._att_map = np.zeros(self._asl_data('m0').get_as_numpy().shape)
        self._t1blgm_map = np.zeros(self._asl_data('m0').get_as_numpy().shape)

    def set_brain_mask(self, brain_mask: ImageIO, label: int = 1):
        """Defines whether a brain a mask is applied to the CBFMapping
        calculation

        A image mask is simply an image that defines the voxels where the ASL
        calculation should be made. Basically any integer value can be used as
        proper label mask.

        A most common approach is to use a binary image (zeros for background
        and 1 for the brain tissues). Anyway, the default behavior of the
        method can transform a integer-pixel values image to a binary mask with
        the `label` parameter provided by the user

        Args:
            brain_mask (np.ndarray): The image representing the brain mask label (int, optional): The label value used to define the foreground tissue (brain). Defaults to 1.
        """
        if not isinstance(brain_mask, ImageIO):
            raise TypeError(
                'The brain_mask parameter must be an instance of ImageIO.'
            )

        _check_mask_values(
            brain_mask, label, self._asl_data('m0').get_as_numpy().shape
        )

        binary_mask = (brain_mask.get_as_numpy() == label).astype(
            np.uint8
        ) * label
        self._brain_mask = binary_mask

    def get_brain_mask(self):
        """Get the brain mask image

        Returns:
            (np.ndarray): The brain mask image
        """
        return self._brain_mask

    def set_cbf_map(self, cbf_map: ImageIO):
        """Set the CBF map to the MultiTE_ASLMapping object.

        Note:
            The CBF maps must have the original scale in order to calculate the
            T1blGM map correclty. Hence, if the CBF map was made using
            CBFMapping class, one can use the 'cbf' output.

        Args:
            cbf_map (ImageIO): The CBF map that is set in the MultiTE_ASLMapping object
        """
        self._cbf_map = cbf_map.get_as_numpy()

    def get_cbf_map(self) -> np.ndarray:
        """Get the CBF map storaged at the MultiTE_ASLMapping object

        Returns:
            (ImageIO): The CBF map that is storaged in the
            MultiTE_ASLMapping object
        """
        return self._cbf_map

    def set_att_map(self, att_map: ImageIO):
        """Set the ATT map to the MultiTE_ASLMapping object.

        Args:
            att_map (ImageIO): The ATT map that is set in the MultiTE_ASLMapping object
        """
        self._att_map = att_map.get_as_numpy()

    def get_att_map(self):
        """Get the ATT map storaged at the MultiTE_ASLMapping object

        Returns:
            (ImageIO): The ATT map that is storaged in the
            MultiTE_ASLMapping object
        """
        return self._att_map

    def get_t1blgm_map(self):
        """Get the T1blGM map storaged at the MultiTE_ASLMapping object

        Returns:
            (ImageIO): The T1blGM map that is storaged in the
            MultiTE_ASLMapping object
        """
        return self._t1blgm_map

    def create_map(
        self,
        ub: list = [2500.0],
        lb: list = [40.0],
        par0: list = [400.0],
        cores=cpu_count(),
        smoothing=None,
        smoothing_params=None,
        suppress_warnings=True,
    ):
        """Create multi-TE ASL maps including T1 blood-gray matter exchange (T1blGM).

        This method performs advanced multi-echo ASL analysis to generate tissue-specific
        T1 relaxation maps that characterize blood-to-gray matter water exchange. The
        analysis uses multiple echo times to separate blood and tissue signal contributions.

        The method implements the multi-compartment TE ASL model described in:
        "Ultra-long-TE arterial spin labeling reveals rapid and brain-wide
        blood-to-CSF water transport in humans", NeuroImage, 2022.
        doi: 10.1016/j.neuroimage.2021.118755

        Note:
            The CBF and ATT maps can be provided before calling this method,
            using the set_cbf_map() and set_att_map() methods. If not provided,
            basic CBF/ATT maps are automatically calculated using the CBFMapping class.

        Note:
            The CBF map must be in original scale (not normalized) to perform the
            correct multiTE-ASL model fitting. Use the 'cbf' output from CBFMapping,
            not the 'cbf_norm' version.

        Exchange time is the minimum of the echo-decay curve in that voxel.
        The seven post-labeling delays are averaged at each echo, and echoes
        with a negative mean are left out. The grid runs from 40 to 2500 ms.
        The stored value is that minimum. A minimum on either end is kept and
        marked. A voxel with fewer than four positive echoes is zero. Nothing
        is replaced by the initial guess. The returned CBF map stays the
        Buxton estimate. The map is not rescaled.

        Note:
            Consider applying spatial smoothing to the output T1blGM map to improve
            SNR. The create_map() method does not apply filtering by default to
            preserve spatial resolution.

        Args:
            ub (list, optional): Upper end of the exchange-time grid. Defaults to [2500.0].
            lb (list, optional): Lower end of the exchange-time grid. Defaults to [40.0].
            par0 (list, optional): Kept for compatibility. The decay fit does not
                substitute this value. Defaults to [400.0].
            cores (int, optional): Number of CPU threads for parallel processing.
                Defaults to all available cores.
            smoothing (str, optional): Type of spatial smoothing filter to apply.
                Options: None (default, no smoothing), 'gaussian', 'median'.
                Smoothing is applied to all output maps after reconstruction.
            smoothing_params (dict, optional): Parameters for the smoothing filter.
                For 'gaussian': {'sigma': float} (default: 1.0)
                For 'median': {'size': int} (default: 3)
            suppress_warnings (bool, optional): Whether to suppress warnings during
                processing. Defaults to True.

        Returns:
            dict: Dictionary containing:
                - 'cbf': Basic CBF map in original units (ImageIO)
                - 'cbf_norm': Normalized CBF in mL/100g/min (ImageIO)
                - 'att': Arterial transit time in ms (ImageIO)
                - 't1blgm': T1 blood-gray matter exchange time in ms (ImageIO)
                All maps are smoothed if smoothing is enabled.

        Examples:
            Basic multi-TE ASL analysis:
            >>> from asltk.asldata import ASLData
            >>> from asltk.reconstruction import MultiTE_ASLMapping
            >>> from asltk.utils.io import ImageIO
            >>> import numpy as np
            >>> # Load multi-TE ASL data
            >>> asl_data = ASLData(
            ...     pcasl='./tests/files/pcasl_mte.nii.gz',
            ...     m0='./tests/files/m0.nii.gz',
            ...     te_values=[13.2, 25.7, 50.4],  # Multiple echo times
            ...     ld_values=[1.8, 1.8, 1.8],
            ...     pld_values=[0.8, 1.8, 2.8]
            ... )
            >>> mte_mapper = MultiTE_ASLMapping(asl_data)
            >>> # Set brain mask for faster processing
            >>> brain_mask = ImageIO(image_array=np.ones(asl_data('m0').get_as_numpy().shape))
            >>> mte_mapper.set_brain_mask(brain_mask)
            >>> # Generate all maps
            >>> results = mte_mapper.create_map() # doctest: +SKIP


            Custom parameters for specific analysis:
            >>> # For expected shorter T1blGM values (faster exchange)
            >>> results = mte_mapper.create_map(
            ...     ub=[600.0],        # Lower upper bound
            ...     lb=[50.0],         # Minimum realistic T1
            ...     par0=[300.0]       # Lower initial guess
            ... ) # doctest: +SKIP

            Apply spatial smoothing to improve SNR:
            >>> # Gaussian smoothing with default sigma=1.0
            >>> results_smooth = mte_mapper.create_map(
            ...     smoothing='gaussian'
            ... ) # doctest: +SKIP
            >>> # Custom smoothing parameters
            >>> results_custom = mte_mapper.create_map(
            ...     smoothing='gaussian',
            ...     smoothing_params={'sigma': 1.5}
            ... ) # doctest: +SKIP
            >>> # Median filtering for edge preservation
            >>> results_median = mte_mapper.create_map(
            ...     smoothing='median',
            ...     smoothing_params={'size': 5}
            ... ) # doctest: +SKIP

        Raises:
            ValueError: If cores parameter is invalid or required data is missing.

        See Also:
            set_cbf_map(): Provide pre-computed CBF map
            set_att_map(): Provide pre-computed ATT map
            CBFMapping: For basic CBF/ATT mapping
        """
        # Use context manager to suppress warnings if requested
        with warnings.catch_warnings():
            if suppress_warnings:
                # Filter common warnings that might appear during fitting and processing
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                warnings.filterwarnings('ignore', category=UserWarning)
                warnings.filterwarnings(
                    'ignore', category=np.VisibleDeprecationWarning
                )

            self._basic_maps.set_brain_mask(
                ImageIO(image_array=self._brain_mask)
            )

            te_arr = self._asl_data.get_te()
            pld_arr = self._asl_data.get_pld()
            pcasl = self._asl_data('pcasl').get_as_numpy()
            if (
                pcasl.ndim != 5
                or pcasl.shape[0] != len(te_arr)
                or pcasl.shape[1] != len(pld_arr)
            ):
                raise ValueError(
                    'Multi-TE pCASL must be shaped (n_TE, n_PLD, z, y, x). '
                    f'Got {pcasl.shape} for {len(te_arr)} echoes and '
                    f'{len(pld_arr)} post-labeling delays.'
                )

            basic_maps = {'cbf': self._cbf_map, 'att': self._att_map}
            if np.mean(self._cbf_map) == 0 or np.mean(self._att_map) == 0:
                # If the CBF/ATT maps are zero (empty), then a new one is created
                print(
                    '[blue][INFO] The CBF/ATT map were not provided. Creating these maps before next step...'
                )
                basic_maps = self._basic_maps.create_map()
                self._cbf_map = basic_maps['cbf'].get_as_numpy()
                self._att_map = basic_maps['att'].get_as_numpy()

            global asl_data, brain_mask, cbf_map, att_map, t2bl, t2gm
            asl_data = self._asl_data
            brain_mask = self._brain_mask
            cbf_map = self._cbf_map
            att_map = self._att_map
            ld_arr = self._asl_data.get_ld()
            t2bl = self.T2bl
            t2gm = self.T2gm

            x_axis = self._asl_data('m0').get_as_numpy().shape[2]   # height
            y_axis = self._asl_data('m0').get_as_numpy().shape[1]   # width
            z_axis = self._asl_data('m0').get_as_numpy().shape[0]   # depth

            tblgm_map_shared = Array('d', z_axis * y_axis * x_axis, lock=False)

            with Pool(
                processes=cores,
                initializer=_multite_init_globals,
                initargs=(
                    cbf_map,
                    att_map,
                    brain_mask,
                    asl_data,
                    ld_arr,
                    pld_arr,
                    te_arr,
                    tblgm_map_shared,
                    t2bl,
                    t2gm,
                ),
            ) as pool:
                with Progress() as progress:
                    task = progress.add_task(
                        'multiTE-ASL processing...', total=x_axis
                    )
                    results = [
                        pool.apply_async(
                            _tblgm_multite_process_slice,
                            args=(i, x_axis, y_axis, z_axis, par0, lb, ub),
                            callback=lambda _: progress.update(
                                task, advance=1
                            ),
                        )
                        for i in range(x_axis)
                    ]
                    for result in results:
                        result.wait()

            self._t1blgm_map = np.frombuffer(tblgm_map_shared).reshape(
                z_axis, y_axis, x_axis
            )

            # Prepare output maps
            base_volume = ImageIO(self._asl_data('m0').get_image_path())
            cbf_map_image = clone_image(base_volume)
            cbf_map_image.update_image_data(
                self._cbf_map, self._asl_data._asl_image._average_m0
            )

            cbf_map_norm_image = clone_image(base_volume)
            cbf_map_norm_image.update_image_data(
                self._cbf_map * (60 * 60 * 1000),
                self._asl_data._asl_image._average_m0,
            )

            att_map_image = clone_image(base_volume)
            att_map_image.update_image_data(
                self._att_map, self._asl_data._asl_image._average_m0
            )

            t1blgm_map_image = clone_image(base_volume)
            t1blgm_map_image.update_image_data(
                self._t1blgm_map, self._asl_data._asl_image._average_m0
            )

            # Create output maps dictionary
            output_maps = {
                'cbf': cbf_map_image,
                'cbf_norm': cbf_map_norm_image,
                'att': att_map_image,
                't1blgm': t1blgm_map_image,
            }

            # Apply smoothing if requested
            return _apply_smoothing_to_maps(
                output_maps, smoothing, smoothing_params
            )

    def _adjust_image_limits(self, map, init_guess):
        """Adjust image limits by rescaling values within realistic bounds.

        This method removes outliers and rescales T1csfGM values to a realistic
        physiological range based on the initial guess parameter.

        Args:
            map (np.ndarray): The T1csfGM map to adjust
            init_guess (float): Initial guess value used for determining bounds

        Returns:
            np.ndarray: Adjusted map with values rescaled to [0, 2*init_guess]
        """
        # Remove voxels that failed fitting (still at initial guess)
        img = sitk.GetImageFromArray(map * (map != init_guess))

        upper_limit = 2 * init_guess
        lower_limit = 0.0

        rescaler = sitk.RescaleIntensityImageFilter()
        rescaler.SetOutputMaximum(upper_limit)
        rescaler.SetOutputMinimum(lower_limit)

        img_rescaled = rescaler.Execute(img)

        return sitk.GetArrayFromImage(img_rescaled)


def _multite_init_globals(
    cbf_map_,
    att_map_,
    brain_mask_,
    asl_data_,
    ld_arr_,
    pld_arr_,
    te_arr_,
    tblgm_map_,
    t2bl_,
    t2gm_,
):   # pragma: no cover
    # indirect call method by CBFMapping().create_map()
    global cbf_map, att_map, brain_mask, asl_data, ld_arr, te_arr, pld_arr, tblgm_map, t2bl, t2gm
    cbf_map = cbf_map_
    att_map = att_map_
    brain_mask = brain_mask_
    asl_data = asl_data_
    ld_arr = ld_arr_
    pld_arr = pld_arr_
    te_arr = te_arr_
    tblgm_map = tblgm_map_
    t2bl = t2bl_
    t2gm = t2gm_


STATUS_FAILED = 0
STATUS_IDENTIFIED = 1
STATUS_PRIOR = 2
STATUS_CENSORED = 3


def exchange_profile(
    signal,
    xdata,
    m0,
    flow0,
    arrival,
    t2b,
    t2gm,
    low=30.0,
    high=1200.0,
    prior=400.0,
    flat=0.05,
    nodes=16,
):
    """Exchange time from a flow profile.

    The signal is linear in flow, so each exchange time has a closed-form
    scale, clipped to 0.2–5 times the Buxton flow. Arrival stays fixed.
    """
    signal = np.asarray(signal, dtype=np.float64)
    grid = np.geomspace(low, high, nodes)
    grid[0] = low
    grid[-1] = high
    errors = np.empty(nodes, dtype=np.float64)
    for index, exchange in enumerate(grid):
        template = asl_model_multi_te(
            xdata[:, 0],
            xdata[:, 1],
            xdata[:, 2],
            m0,
            1.0,
            arrival,
            t2b=t2b,
            t2csf=t2gm,
            tblcsf=float(exchange),
        )
        denom = float(np.dot(template, template))
        if denom <= 0.0 or not np.isfinite(denom):
            errors[index] = np.inf
            continue
        flow = float(np.dot(template, signal) / denom)
        flow = min(max(flow, 0.2 * flow0), 5.0 * flow0)
        residual = signal - flow * template
        errors[index] = float(np.dot(residual, residual))
    if not np.isfinite(errors).any():
        return 0.0, STATUS_FAILED
    best_at = int(np.argmin(errors))
    best = float(errors[best_at])
    scale = best if best > 0.0 else 1.0
    low_gap = (float(errors[0]) - best) / scale
    high_gap = (float(errors[-1]) - best) / scale
    on_bound = best_at == 0 or best_at == nodes - 1
    if on_bound:
        other = high_gap if best_at == 0 else low_gap
        if other >= flat:
            return float(grid[best_at]), STATUS_CENSORED
        return float(prior), STATUS_PRIOR
    if low_gap >= flat and high_gap >= flat:
        return float(grid[best_at]), STATUS_IDENTIFIED
    return float(prior), STATUS_PRIOR


def exchange_decay(
    echo_means,
    te,
    t2b=165.0,
    t2t=75.0,
    low=40.0,
    high=2500.0,
    nodes=24,
):
    """Exchange time from the echo-decay curve of one voxel.

    The post-labeling delays are already averaged. Each exchange time has one
    positive amplitude. The returned value is the grid minimum. A minimum on
    either end is kept, not replaced.
    """
    observed = np.asarray(echo_means, dtype=np.float64)
    times = np.asarray(te, dtype=np.float64)
    keep = observed > 0.0
    if int(keep.sum()) < 4:
        return 0.0, STATUS_FAILED
    observed = observed[keep]
    times = times[keep]
    grid = np.geomspace(low, high, nodes)
    grid[0] = low
    grid[-1] = high
    errors = np.empty(nodes, dtype=np.float64)
    for index, exchange in enumerate(grid):
        blood = np.exp(-times / float(exchange))
        predicted = blood * np.exp(-times / t2b) + (1.0 - blood) * np.exp(
            -times / t2t
        )
        denom = float(np.dot(predicted, predicted))
        if denom <= 0.0 or not np.isfinite(denom):
            errors[index] = np.inf
            continue
        amplitude = float(np.dot(predicted, observed) / denom)
        if amplitude <= 0.0:
            errors[index] = np.inf
            continue
        residual = observed - amplitude * predicted
        errors[index] = float(np.dot(residual, residual))
    if not np.isfinite(errors).any():
        return 0.0, STATUS_FAILED
    best_at = int(np.argmin(errors))
    if best_at == 0 or best_at == nodes - 1:
        return float(grid[best_at]), STATUS_CENSORED
    return float(grid[best_at]), STATUS_IDENTIFIED


def _tblgm_multite_process_slice(
    i, x_axis, y_axis, z_axis, par0, lb, ub
):   # pragma: no cover
    # indirect call method by CBFMapping().create_map()
    del par0
    exchange_low = float(lb[0])
    exchange_high = float(ub[0])
    for j in range(y_axis):
        for k in range(z_axis):
            if brain_mask[k, j, i] == 0:
                continue
            index = k * (y_axis * x_axis) + j * x_axis + i
            echo_means = (
                asl_data('pcasl').get_as_numpy()[:, :, k, j, i].mean(axis=1)
            )
            exchange, _status = exchange_decay(
                echo_means,
                te_arr,
                t2b=t2bl,
                t2t=t2gm,
                low=exchange_low,
                high=exchange_high,
            )
            tblgm_map[index] = exchange


def _multite_create_x_data(ld, pld, te):   # pragma: no cover
    # pCASL is (n_TE, n_PLD, z, y, x). Flattening a voxel makes PLD fastest,
    # so the echo is the outer loop and the post-labeling delay is the inner one.
    Xdata = np.zeros((len(te) * len(pld), 3))

    count = 0
    for echo in te:
        for duration, delay in zip(ld, pld):
            Xdata[count] = [duration, delay, echo]
            count += 1

    return Xdata
