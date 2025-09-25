import numpy as np
from scipy.stats import multivariate_normal

from ...base import Property
from ...types.array import CovarianceMatrix
from ..base import LinearModel, GaussianModel
from .base import MeasurementModel
from ...types.state import RandomMatrixState


# TODO: Probably should call this LinearGaussianMeasurementModel
class LinearGaussian(MeasurementModel, LinearModel, GaussianModel):
    r"""This is a class implementation of a time-invariant 1D
    Linear-Gaussian Measurement Model.

    The model is described by the following equations:

    .. math::

      y_t = H_k*x_t + v_k,\ \ \ \   v(k)\sim \mathcal{N}(0,R)

    where ``H_k`` is a (:py:attr:`~ndim_meas`, :py:attr:`~ndim_state`) \
    matrix and ``v_k`` is Gaussian distributed.

    """

    noise_covar: CovarianceMatrix = Property(doc="Noise covariance")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.noise_covar, CovarianceMatrix):
            self.noise_covar = CovarianceMatrix(self.noise_covar)

    @property
    def ndim_meas(self):
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return len(self.mapping)

    def matrix(self, **kwargs):
        """Model matrix :math:`H(t)`

        Returns
        -------
        :class:`numpy.ndarray` of shape \
        (:py:attr:`~ndim_meas`, :py:attr:`~ndim_state`)
            The model matrix evaluated given the provided time interval.
        """

        model_matrix = np.zeros((self.ndim_meas, self.ndim_state))
        for dim_meas, dim_state in enumerate(self.mapping):
            if dim_state is not None:
                model_matrix[dim_meas, dim_state] = 1

        return model_matrix

    def function(self, state, noise=False, **kwargs):
        """Model function :math:`h(t,x(t),w(t))`

        Parameters
        ----------
        state: :class:`~.State`
            An input state
        noise: :class:`numpy.ndarray` or bool
            An externally generated random process noise sample (the default is
            `False`, in which case no noise will be added
            if 'True', the output of :meth:`~.Model.rvs` is added)

        Returns
        -------
        :class:`numpy.ndarray` of shape (:py:attr:`~ndim_meas`, 1)
            The model function evaluated given the provided time interval.
        """

        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        return self.matrix(**kwargs)@state.state_vector + noise

    def covar(self, **kwargs):
        """Returns the measurement model noise covariance matrix.

        Returns
        -------
        :class:`~.CovarianceMatrix` of shape\
        (:py:attr:`~ndim_meas`, :py:attr:`~ndim_meas`)
            The measurement noise covariance.
        """

        return self.noise_covar


class RandomMatrixLinearGaussianMeasurementModel(LinearGaussian):
    """
    Linear-Gaussian measurement model for Random Matrix states.

    This model extends :class:`~.LinearGaussian` to generate sets of
    measurements for extended targets represented by
    :class:`~.RandomMatrixState`. Instead of a single point measurement,
    multiple detections are drawn around the kinematic state, spatially
    distributed according to the target's extent (shape matrix).

    Attributes
    ----------
    mean_num_measurements : int
        Mean number of measurements expected per time step. The actual number
        per call is drawn from a Poisson distribution with this mean.

    Notes
    -----
    - The extent distribution is modeled as a multivariate normal with zero
      mean and covariance equal to the shape matrix scaled by
      ``1 / (d + 2)``, where ``d`` is the measurement dimension.
    - The :meth:`function` method returns a stack of measurements
      (`ndim_meas × N`) for the input state, where `N` is the number of
      measurements drawn in that call.
    """

    mean_num_measurements: int = Property(
        doc="Mean number of measurements expected per time step."
    )

    @property
    def scale(self) -> float:
        """Scaling factor for the spatial distribution of extent-derived measurements.

        Computed as ``1 / (len(self.mapping) + 2)``, where
        ``len(self.mapping)`` is the measurement dimension.
        """
        return 1.0 / (len(self.mapping) + 2)

    def function(self, state: RandomMatrixState, noise=False, **kwargs):
        """Model function :math:`h(t,x(t),w(t))`

        Parameters
        ----------
        state: :class:`~.RandomMatrixState`
            An input state
        noise: :class:`numpy.ndarray` or bool
            An externally generated random process noise sample (the default is
            `False`, in which case no noise will be added
            if 'True', the output of :meth:`~.Model.rvs` is added)

        Returns
        -------
        :class:`numpy.ndarray` of shape (:py:attr:`~ndim_meas`, 1)
            The model function evaluated given the provided time interval.
        """
        assert isinstance(state, RandomMatrixState)
        num_measurements = np.random.poisson(self.mean_num_measurements)
        expected_measurement = self.matrix(**kwargs) @ state.state_vector
        random_matrix_spatial_distribution = multivariate_normal.rvs(
            np.zeros(self.ndim), state.shape_matrix * self.scale, num_measurements).T

        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=num_measurements, **kwargs)
            else:
                noise = 0
        return expected_measurement + random_matrix_spatial_distribution + noise

