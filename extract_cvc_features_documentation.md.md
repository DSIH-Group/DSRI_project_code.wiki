## Table of Contents:



1. Imports
2. Functions
3. Main script


## Imports



1. os 
2. Numpy (as np)
3. xml.etree.ElementTree as ET
4. zoom from scipy.ndimage
5. Classifier_INCEPTION from classifiers.inception
6. Pandas as pd


## Defined Functions



1. `def load_cvc_sample(filename, target_time_steps=250):`
    * Purpose: To open the XML file containing the data from which features will be extracted from. The XML file contains right hand and left hand data in separate sixteen-element-one-dimensional vectors at each timestamp, where the first twelve elements of the vector are either left hand data or right hand data. 
    * The function takes the filename and the target time steps as parameters. The time steps are manually set because the original number of time steps is too large for efficient extraction.
    * How it works:
        * Reads file content with ‘r’
        * Parses the string content into an XML element tree (root)
        * Empty lists are initialized (left and right). The ‘transform’ string is the representation of the first 12 values in the 1D vector corresponding to RH and LH respectively.
        * Depending on the ‘DeviceName’ attribute, the loop appends the 12 values to either the left or the right lists.
        * Defines the function:` def resample(arr)`
            * Purpose: Resampling function. Takes a numpy array with shape (time steps, original_features)
            * If orig = arr.shape[0]
                * Stores the original number of time steps
            * For generalization and error prevention: If the original number matches the target_time_steps (i.e 250) return unchanged.
            * Otherwise, if the target_time_steps is different, calculate the scaling factor.
            * Performs zoom on the array for resizing.
                * Takes an array and a zoom factor for each dimension
                * zoom = [factor, 1]:
                    1. Scale the time dimension (first dimension) by the calculated zoom factor
                    2. Keep the second dimension (zoom factor = 1 for second dimension), which represents the number of channels, unchanged.
                * Order = 1 means linear interpolation for smooth resampling (order = 1 and order = 3 seem to be common default values).Calculates intermediate values by a straight-line approximation between known data points.
                * Returns the resampled array.
        * Call the function resample(arr) on the original arrays and assign the resampled arrays into the following variables: lh_rs and rh_rs.
        * Return the arrays. Shape at this point: (target_time_steps, channels)
2. `def load_all_cvc(directory, target_time_steps=250):`
    * Purpose: Loads all the cvc dataset. Takes the directory as well as the target_time_steps as parameters.
    * How it works:
        * X_lh and X_rh will store the processed data for LH and RH for all files
        * Lists all files in the directory sorted alphabetically
        * Skips files that do not end in ‘.xml’
        * Loads the data using a previously defined function (load_cvc_sample which has the built in function for resampling)
        * Collects resampled data into lists
        * Lists are stacked into 3D arrays using the numpy stack method along axis 0. This inserts a num_samples variable at the very beginning. Shape at this point: (N, 250 (i.e target_time_steps), 12 (i.e channels))
3. `def extract_two_feature_sets(cvc_dir, weights_path, output_dir):`
    * Purpose: Load all data, run it through the pretrained InceptionTime model, extract left hand and right hand features separately, save features based on subdataset and left/right hand. Takes the CVC directory, path to pre-trained weights, an output directory as parameters.
    * How it works:
        * Loads the samples from the appropriate directory using the load_all_cvc function.
        * Defining input shape to match what the model expects (250 time steps, 12 channels) → excludes batch size
        * Setting the number of classes to 6 in order to match the pretrained InceptionTime model.
        * Creating an instance of the InceptionTime classifier and storing it in the ‘classifier’ variable.
            * Build = True builds the keras model architecture
        * model.load_weights(..) loads the weights from the pretrained model using the pre-defined input shape.
        * Build a feature extractor model from the classifier using pre-defined input shape → model outputs features instead of class probabilities due to extraction before the Global Average Pooling layer. Feature extractor is saved in the variable ‘feat_ext’.
            * The build_feature_extractor documentation is available in the ‘InceptionTime Documentation: Hand-tracing main.py’ documentation.
        * Left hand data is passed through the built feature extractor using feat_ext.predict(..). The same goes for the right hand data.
        * If the output directory for saving doesn’t exist, create one. Left hand and right hand features are saved separately in .npy binary format (3D because the GRU model that we will pass the extracted features to requires this shape).


## Main Script



1. Path to the pretrained weights is set in pretrained_weights.
2. All directories for every subdataset are specified (there are four subdatasets: 2015 tracking data, 2016 Session1, 2016 Session2, 2016 Session3). 
3. Manually set the path for your output folders (where the left hand/ right hand features for each subdataset will be saved).
4. extract_two_feature_sets(data_directory, pretrained_weights, output_directory) is called on all subdatasets.
5. extract_two_feature_sets(...) will go through each folder, extract LH and RH features from every XML file in that folder and save to the respective output directories.
6. Shape at this point is a .npy file for LH and RH extracted features (respectively) for each of the four datasets. So at the end of this script, there are eight files. Two files are saved to each of the four directories (a left hand features file and a right hand features file saved for each subdataset).