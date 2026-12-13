"""When things happen."""
import numpy as np

LOOP = 30.0          # length of the film in seconds
T0 = 2.4             # the spark reaches the tree
BEAT = 0.6

# moments when a quarter of the bulbs wink
BEATS = np.array([
    2.4, 3.3, 3.6, 4.2, 4.8, 5.4, 6, 6.6, 7.2, 7.5, 7.8, 8.1, 8.4, 9.3, 9.6, 10.2, 10.8,
    12, 12.9, 13.2, 13.8, 14.4, 15.3, 15.6, 16.2, 16.8, 17.1, 17.4, 18, 18.3, 18.6, 19.2,
    19.8, 20.4, 21.6, 22.5, 22.8, 23.4, 24, 24.6, 25.2, 25.8, 26.4, 26.7, 27, 27.3, 27.6,
    28.5, 28.8, 29.4, 30, 31.2, 32.1, 33.1, 34.4, 34.7,
])
