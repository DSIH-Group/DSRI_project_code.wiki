## Table of Contents:



1. Imports
2. Functions
3. Purpose of this file (load_motionsensehar.py)


## Imports



1. Numpy as np
2. zoom from scipy.ndimage


## Functions



1. `def load_motionsensehar(train_file='MotionSenseHAR_TRAIN.ts', test_file='MotionSenseHAR_TEST.ts'):`
    * Purpose of this function: To call another function that reads both the data.train file and the data.test file. Returns the files.
    * Takes two strings as parameters (train_file, test_file). These parameters are set manually but can be changed.
    * How it works:
        * Takes a train file and a test file as parameters then calls the later-implemented function read_ts_file(...) on each of those.
        * Returns the data that was in the train and test files as 3D numpy arrays. 
2. `def read_ts_file(filename, target_time_steps = 250): `
    * Purpose: reads the .test and .train files for MotionSenseHAR data, reshapes into 3D numpy arrays suitable for InceptionTime, resamples the original number of time steps to the desired number of timesteps (small number) to avoid having hundreds of thousands of features when performing feature extracting (difficult to deal with). 
    * Parameters: The filename and the desired number of time steps.
    * How it works:
        * The function opens the file specified with ‘filename’ and reads it.
        * Skips metadata lines since the model only needs raw data but keeps the label as a string.
        * Splits the data by ‘:’ since that is how MotionSenseHAR data is split. 
        * Everything except the last element is taken as channel/dimension data (because the last element is the label)
        * Loops over every channel string
            * Removes whitespace, splits by commas, converts strings to floats, then appends to an array called ‘channels’ 
            * ‘channels’ is converted to a numpy array
            * current_time_steps is specified using indices.
            * zoom_factor (for resampling) is calculated using the target time steps and the original time steps.
            * Performs zoom on the array for resizing.
                * Takes an array and a zoom factor for each dimension
                * zoom = [factor, 1]:
                    * Scale the time dimension (first dimension) by the calculated zoom factor
                    * Keep the second dimension (zoom factor = 1 for second dimension), which represents the number of channels, unchanged.
                * Order = 1 means linear interpolation for smooth resampling (order = 1 and order = 3 seem to be common default values). Calculates intermediate values by a straight-line approximation between known data points.
                * Returns the resampled data array.
                * Returns the label array.


## Purpose of this file

This file load_motionsensehar.py is used in main.py in order to load, resample, and arrange the MotionSenseHAR data into a format that InceptionTime accepts. Find the main.py documentation in the following ‘InceptionTime documentation: main.py’
