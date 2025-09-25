from datetime import datetime, timedelta
import numpy as np

from stonesoup.metricgenerator.manager import MultiManager
from stonesoup.metricgenerator.wasserstein import WassersteinBuresMetric
from stonesoup.models.measurement.linear import RandomMatrixLinearGaussianMeasurementModel
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, \
    ConstantVelocity
from stonesoup.predictor.kalman import RandomMatrixKalmanPredictor
from stonesoup.types.array import CovarianceMatrix
from stonesoup.types.array import StateVector
from stonesoup.types.detection import Detection
from stonesoup.types.groundtruth import GroundTruthPath
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.multihypothesis import MultipleHypothesis
from stonesoup.types.state import GaussianState, RandomMatrixState, RandomMatrixGaussianState
from stonesoup.types.track import Track
from stonesoup.updater.kalman import RandomMatrixKalmanUpdater
from stonesoup.plotter import MetricPlotter, Plotter


# definition and modeling of our target
class MyExtendedObject:
    def __init__(self, x, y, v, l, w, phi, theta):
        self.x = x        # position x
        self.y = y        # position y
        self.phi = phi    # heading angle
        self.v = v        # velocity
        self.l = l        #  length
        self.w = w        # width
        self.theta = theta  # steering angle

    def update_object(self, delta_t):
        """Update the object state over time interval delta_t."""
        dist = self.v * delta_t
        alpha = dist / self.l * 2 * np.tan(self.theta)
        R = dist / alpha if alpha != 0 else np.inf  # avoid divide by zero

        self.x = self.x + R * np.cos(self.phi + np.pi/2) + R * np.cos(self.phi + 3*np.pi/2 + alpha)
        self.y = self.y + R * np.sin(self.phi + np.pi/2) + R * np.sin(self.phi + 3*np.pi/2 + alpha)
        self.phi = self.phi - self.theta

    def kinematic_state(self):
        """Return state vector [x, vx, y, vy]."""
        vx = self.v * np.cos(self.phi)
        vy = self.v * np.sin(self.phi)
        return np.array([self.x, vx, self.y, vy])

    def get_ellipse(self):
        """Return random matrix ellipse (shape matrix) of object."""
        w2 = self.w / 2
        l2 = self.l / 2
        phi = self.phi

        rot = np.array([
            [np.cos(phi), -np.sin(phi)],
            [np.sin(phi), np.cos(phi)]
        ])
        T = np.diag([l2 ** 2, w2 ** 2])
        C = rot @ T @ rot.T
        return C

    def get_random_matrix_state(self, timestamp):
        """Return random matrix state vector [x, vx, y, vy] with shape matrix."""
        return RandomMatrixState(state_vector=StateVector(self.kinematic_state()),
                                shape_matrix=CovarianceMatrix(self.get_ellipse()),
                                timestamp=timestamp)


target = MyExtendedObject(0, 100, v=10, l=15, w=6, phi=np.deg2rad(180), theta=np.deg2rad(-5))


# The clock starts
start_time = datetime.now().replace(microsecond=0)
np.random.seed(1991)
q = 1
transition_model = CombinedLinearGaussianTransitionModel([ConstantVelocity(q),
                                                          ConstantVelocity(q)])

# Measurement noise covariance
R = np.eye(2) * 10
# initial position covariance matrix
P0 = np.eye(4) * 50
# mean number of measurements per scan for the extended target
mean_num_measurements = 30

timesteps = [start_time]
# initial true state of the target
initial_state = target.get_random_matrix_state(start_time)
truth = GroundTruthPath(initial_state)

num_steps = 20
for k in range(1, num_steps + 1):
    target.update_object(delta_t=1.0)
    timestamp = start_time+timedelta(seconds=k)
    timesteps.append(timestamp)
    truth.append(target.get_random_matrix_state(timestamp))


measurement_model = RandomMatrixLinearGaussianMeasurementModel(
    mean_num_measurements=mean_num_measurements,
    ndim_state=4,  # Number of state dimensions (position and velocity in 2D)
    mapping=(0, 2),  # Mapping measurement vector index to state index
    noise_covar=R
    )


# Generate the measurements
all_measurements = []
for state in truth:
    measurement_set = set()
    measurements = measurement_model.function(state, noise=True)
    for j in range(measurements.shape[1]):
        measurement_set.add(Detection(measurements[:, j],
                                  timestamp=state.timestamp,
                                  measurement_model=measurement_model))
    all_measurements.append(measurement_set)


#%% md
# ## Plot the data
#%%
from stonesoup.plotter import AnimatedPlotterly

plotter = AnimatedPlotterly(timesteps, tail_length=0)
plotter.plot_measurements(all_measurements, [0, 2])
plotter.fig

#%% md
# ## Prepare the estimator
#%%
initial_prior = RandomMatrixGaussianState(state_vector=StateVector(truth[0].state_vector),
                                          shape_matrix=CovarianceMatrix(np.eye(2)) * 1000,
                                          alpha=1.0,
                                          covar=CovarianceMatrix(P0),
                                          timestamp=start_time)

time_interval = timedelta(seconds=1)
rm_predictor = RandomMatrixKalmanPredictor(transition_model, tau=1)
rm_updater = RandomMatrixKalmanUpdater(measurement_model)

# run the tracker
track = Track([initial_prior])

for k, measurements in enumerate(all_measurements):
    prediction = rm_predictor.predict(track[-1], timestamp=start_time+timedelta(seconds=k+1))
    hypothesis = MultipleHypothesis([SingleHypothesis(prediction, measurement) for measurement in measurements])
    if hypothesis:
        update = rm_updater.update(hypothesis)
    else:
        update = prediction
    track.append(update)

#%%
# This function replaces the covariance of a track with its ellipse shape estimate. This is just for plotting purpose.
def random_matrix_track(track):
    states = []
    for state in track:
        assert isinstance(state, RandomMatrixGaussianState) or isinstance(state, RandomMatrixState)
        states.append(GaussianState(state.state_vector[[0, 2]].ravel(), state.shape_matrix, state.timestamp))
    return Track(states)
#%%
# plotter = AnimatedPlotterly(timesteps, tail_length=0)
# plotter.plot_measurements(all_measurements, [0, 2])
# # plotter.plot_tracks({track}, [0, 2], uncertainty=True, label='Track')
# plotter.plot_tracks({random_matrix_track(track)}, [0, 1], uncertainty=True, label='Track shape')
#
# plotter.fig

plotter = Plotter()
# plotter.plot_ground_truths({truth}, [0, 2], color='black')
plotter.plot_tracks({random_matrix_track(truth)}, [0,1], uncertainty=True, label='Truth Track')
plotter.plot_tracks({random_matrix_track(track)}, [0,1], uncertainty=True, label='Random Matrix Track')
plotter.fig.show()

#%%
# 1) Create the metric generator
wb_metric = WassersteinBuresMetric(
    penalty=np.inf,              # or a finite penalty if sets can be unequal
    generator_name='wb_metric',  # optional label
    tracks_key='tracks',
    truths_key='groundtruth_paths',
)


# 2) Add to a MetricManager and run
manager = MultiManager([wb_metric])
manager.add_data({'tracks': {track}, 'groundtruth_paths': {truth}})

results = manager.generate_metrics()     # dict keyed by generator_name

graph = MetricPlotter()
graph.plot_metrics(results, generator_names=['wb_metric'])

# update y-axis label and title; other subplots are displaying auto-generated title and labels
graph.axes[0].set(ylabel='Error', title='Random Matrix errors (Wasserstein distance)')
graph.fig.show()

