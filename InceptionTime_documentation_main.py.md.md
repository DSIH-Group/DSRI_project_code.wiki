## Table of Contents:



1. Imports
2. Functions
3. Main script
4. Overview of data pipeline


## Imports



1. UNIVARIATE_ARCHIVE_NAMES as ARCHIVE_NAMES from utils.constants
2. Load_motionsehsehar from load_motionsensehar
3. Transform_labels, create_directory from utils.utils
4. sys 
5. sklearn
6. argparse
7. Tensorflow as tf
8. Load_model from tensorflow.keras.models
9. os
10. Pandas as pd


## Defined Functions



1. `def read_all_datasets(root_dir=None, archive_name=None):`
    * Purpose: reads the dataset(s).
    * Takes two parameters (root_dir and archive_name) both are set to none. These parameters were implemented in the original read_all_datasets function and were used to call several datasets from the UCR archive. This does not reflect the goal of loading a single dataset (the 12-channel MotionSenseHAR dataset) so they have been manually set to ‘None’ here. Parameters remain present for generalization and the flexibility of loading multiple datasets (but since they are not used, the function will work fine without as well).
    * How it works: 
        * Accesses a function called load_motionsensehar. This function is implemented in another file. Documentation can be found in ‘Documentation: load_motionsensehar’. 
        * A dictionary of ‘test’ and ‘train’ datasets are returned with:
            * X being the multivariate time series data for either the ‘train’ or ‘test’ MotionSenseHAR data. Shape: 3D.
            * y being the labels (either y_train or y_test) for MotionSenseHAR data. Shape: 1D
2. `def prepare_data(datasets_dict, dataset_name):`
    * Mostly pre-implemented by the original authors of InceptionTime. Takes datasets_dict and dataset_name as parameters. dataset_name is used as subkeys for unpacking the data while dataset_dict allows access to the previously formed dictionary containing the MotionSenseHAR multivariate time series data. 
    * Purpose of the function: Unpacks the feature data (X) and the labels (y) for both training and testing using dataset_name key and ‘train’ or ‘test’ subkeys. The function then transforms the labels (y) into one-hot vectors. 
        * This makes y, which was previously 1-dimensional, 2-dimensional.
        * Note that X (the multivariate data for ‘test’ and ‘train’) remains 3 dimensional.
    * How this works:
        * One-hot encoding converts each class index into a binary class vector. This makes the label (y) go from 1D format to 2D format. 
3. `def create_classifier(classifier_name, input_shape, nb_classes, output_directory, verbose=False, build=True, clf_name=None, **kwargs):`
    * Pre-implemented by the original authors of InceptionTime.
    * Purpose of the function: Creates and returns a classifier object. Allows you to plug in different model architectures without changing the rest of your code.
    * No change to the data shape occurs here. 
    * Parameters: 
        * Classifier name: string. Selects which classifier to create (‘nne’ or ‘inception’)
        * Input shape: shape of the data
        * Number of classes: number of output classes.
        * Output directory: path for saving.
        * ‘verbose = False’: Boolean. Set to False for minimal output (only shows essential information or errors)
        * ‘build = True’: Boolean. Set to True so that it builds the keras model architecture. Only used for the ‘inception’ classifier.
        * clf_name: optional classifier name identifier, passed to classifier constructor.
        * **kwargs. Any additional keyword arguments, forwarded to the ‘inception’ classifier constructor.
    * ‘nne’: loads and returns an instance of Classifier_NNE from the classifiers.nne module.
    * ‘inception’ : loads and returns an instance of Classifier_INCEPTION from the classifiers.inception module.
    * How it works:
        * Depending on classifier_name, the function imports the required module (classifiers.nne or classifiers.inception).
        * The function then instantiates and returns the corresponding classifier class with the provided parameters.
4. `def fit_classifier(classifier, x_train, y_train, x_test, y_test, y_true):`
    * Purpose of the function: Calls the ‘fit’ method of the provided classifier object with the training and testing data and labels. 
    * Parameters:
        * classifier: the classifier object returned from create_classifier(...)
        * x_train, y_train: training data and labels
        * x_test, y_test: testing data and labels.
        * y_true: true labels for validation/evaluation
5. `def get_xp_val(xp):`
    * Preimplemented function.
    * Purpose of the function: organizes various values for hyperparameters such as batch_size, depth, kernel_size, etc so they can be looped through when experimenting/testing.
6. `def extract_features(classifier, x_data, output_directory):`
    * Purpose of the function: To extract features from MotionSenseHAR data. 
    * Parameters:
        * Classifier: Instance of a classifier (like Classifier_INCEPTION or Classifier_NNE). Holds the model architecture, weights directory, batch size, methods like build_feature_extractor.
        * x_data : Input data to extract features from. Shaped (num steps, channels, time steps)
        * Output directory: where the extracted features will be saved.
    * How it works:
        * Checks if the path to output_directory already exists. If not, it creates that directory so the features can be saved there.
        * Calls on build_feature_extractor which is a modification to the original InceptionTime code and is located in the file: inception.py 
        * build_feature_extractor brief documentation:
            * Purpose of this function: Build_feature_extractor builds a keras model that stops before the Global Average Pooling layer.
            * Parameter: input (excluding batch_size) in order for the data to be in a shape the keras model expects.
            * How it works:
                * A keras input layer is created and stored in ‘input_layer’
                * The layer to transform is set as ‘x’
                * input_res keeps track of input residual connections.
                * The for loop:
                    * Runs a loop ‘depth’ times (number of layers stacked)
                    * Applies the transformation which is a set of convolutional layers for extracting features. Uses a function called **_shortcut_layer** (Preimplemented. The function is meant to implement a residual/skip connection between two tensors)
                    * d % 3 == 2 helps with gradient flow as it applies a shortcut connection between input_res and x
                    * Updates the variable ‘input_res’ to ‘x’ for the next residual connection.
                * A keras model object is created with the defined input and output layers (inputs = input_layer, outputs = x).
                * Feature extraction model is returned.
        * Weights are loaded from the saved model (best_model.keras).
        * Predictions are made with a pre-implemented function called ‘predict(...)’ which is defined in inception.py. 
        * The extracted features are saved as .npy files. 
        * Files are also saved as .csv for readability. Using a function save_features_as_csv(...). 
7. `def save_features_as_csv(features, output_directory, filename='extracted_features.csv'):`
    * Purpose of the function: To reshape data into csv-compatible format and save data into a .csv file.
    * Parameters: 
        * Features (data)
        * Output_directory in which the data is saved
        * The filename of the csv features once they are saved.
    * How it works:
        * The features are flattened from 3D to 2D (because CSV requires 2D shape).
        * Numpy arrays are converted into a pandas dataframe. This is easier to save and work with.
        * A path is created for the csv file.
        * .to_csv is a pandas method. Saves the features to the csv file at the csv_path. Index = false prevents pandas from adding numbered indices.


## Main Script



1. A large part of the def main(): was preimplemented.
2. Argument parsing.
    * Uses argparse to parse command-line arguments.
    * mode is a positional argument that decides which block of code to run. Allowed modes:
        * ‘InceptionTime’
        * ‘InceptionTime_xp’
        * ‘run_length_xps’
    * –dataset is an optional argument defaulting to ‘MotionSenseHAR’
    * –train is a boolean flag. If given, training loops will run.
3. Setup and constants
    * root_dir is the base folder where results and data are stored.
    * xps is a list of hyperparameters (experiment parameters) for tuning in the ‘InceptionTime_xp’ mode.
4. Assigning arguments to variables for convenience.
5. ‘InceptionTime’ mode.
    * This block runs the standard InceptionTime model training and ensembling. If mode == ‘InceptionTime’: 
        * set the classifier name to ‘inception’ and run five iterations. 
        * Load all datasets from the archive with read_all_datasets (in our case, this is loading only MotionSenseHAR data).
        * for iter in range(nb_iter_):
            * Iterate five times. 
            * For iteration 0, no suffix. For others, add a suffix like _itr_1.
            * Builds an output directory path.
            * Prepares and loads training and test data for the selected dataset (MotionSenseHAR).
            * Transposes data dimensions to fit the input expected by the InceptionTime model. Shape was previously (samples, channels, timesteps) now changed to (samples, time steps, channels). So that when the data is passed to the extract_features and the build_feature_extractor functions, the model is built with the correct data shape in order for convolutions to be performed across the time dimension.
            * Create output directories for results.
            * If temp_output_directory is None:
                * Training is already done so it skips.
            * Otherwise:
                * Creates the classifier.
                * Trains (fit_classifier)
                * Marks done with a subfolder.
                * Loads the best saved model
                * Extracts the features from the trained classifier.
        * After the iterations, an ensemble classifier (nne) is run on the same dataset. Involves loading data again, creating a new classifier, training, and finishing.
    * elif mode == ‘InceptionTime_xp’:
        * Mostly pre-implemented.
        * Loads datasets.
        * If –train flag is set, run for each hyperparameter in xps.
            * Gets possible values via get_xp_val(xp)
            * For each value, run five iterations.
            * For each iteration:
                * Prepares output folders
                * Loads data
                * If output folder exists, skips
            * Creates an InceptionTime classifier with the current hyperparameter set (**kwargs)
            * Trains and marks as ‘DONE’.
        * Ensembling in ‘InceptionTime_xp’:
            * After hyperparameter tuning, ensemble for each experiment parameter value.
            * Data is loaded again.
            * ‘nne’ is created as a classifier. 
            * Trains ‘nne’. 
    * elif mode == ‘run_length_xps’:
        * Not implemented yet (there for future implementation).
6. Main guard.


## Overview of Data Pipeline



1. Raw data loading
    * Raw time series data is loaded using the load_motionsensehar function, which returns:
        * X_train and X_test: numpy arrays with the shape (num samples, dimensions, time steps) 
        * y_train and y_test: 1D numpy arrays of labels with the shape (num_samples)
2. Dataset dictionary
    * The data is then stored in a dictionary which maintains the shapes from step 1. The data for X is still 3-dimensional and y is 1-dimensional.
3. Inside prepare_data
    * The labels y_train and y_test are normalized to start at zero
    * Labels are converted from 1D arrays to one-hot encoded 2D arrays with the shape (num samples, num classes)
    * Input data X_train and X_test. Since  the MotionSenseHAR data is not univariate, it skips the reshaping and remains 3D.
    * At this point, X_train and X_test are still 3D while y-train and y_test have become 2D due to one-hot encoding.
4. Model training and evaluation (inception or nne classifiers)
    * Data shape doesn’t change. Uses the y data in 2D and the X data in 3D form.
        * X: (num_samples, time steps, channels)
        * y: (num_samples, num_classes)
5. Feature extraction post-training
    * After it goes through feature extraction, the data is 2D (reshaped so that it can be saved into CSV format)
6. CSV:
    * Each row corresponds to one data sample’s features 
    * Each column corresponds to each individual feature value 