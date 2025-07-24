## The parameters tuned in order to improve performance:



* Batch size
* Number of GRU layers
* Size of GRU layers
* Dropout
* Dropout consistency 
* Epochs

## Experiments

Experiment 1 (initial values): 



1. Values used:
    * Batch size: 32
    * Epochs: 10
    * GRU layers: 1
    * GRU layer size: 32
    * Dropout consistency: once after each GRU layer 
    * Dropout: 0.3
2. Results:
    * Test MAE: 0.9295472502708435 
    * Test MSE: 1.0798306465148926 
    * Zero-Rule Regressor MAE: 0.6715526580810547 
    * Zero-Rule Regressor MSE: 0.5001956224441528	

Experiment 2: 



1. Values used:
    * Batch size: 32
    * Epochs: 20
    * GRU layers: 1
    * GRU layer size: 50
    * Dropout consistency: once after each GRU layer 
    * Dropout: 0.3
2. Results:
    * Test MAE: 0.7586460113525391
    * Test MSE: 0.6835726499557495
    * Zero-Rule Regressor MAE: 0.6715526580810547
    * Zero-Rule Regressor MSE: 0.5001956224441528

Experiment 3: 



1. Values used: 
    * Batch size: 64
    * Epochs: 15
    * GRU layers: 2
    * GRU layer size
        * Layer 1: 50
        * Layer 2: 50
    * Dropout consistency: once after each GRU layer 
    * Dropout: 0.3
2. Results:
    * Test MAE: 0.5196388959884644
    * Test MSE: 0.4165533781051636
    * Zero-Rule Regressor MAE: 0.6715526580810547
    * Zero-Rule Regressor MSE: 0.5001956224441528

Experiment 4:



1. Values used: 
    * Batch size: 64
    * Epochs: 15
    * GRU layers: 3
    * GRU layer size:
        * Layer 1: 100
        * Layer 2: 50
        * Layer 3: 25
    * Dropout: 0.3
    * Dropout consistency: once after each GRU layer 
2. Results:
    * Test MAE: 0.5096365213394165
    * Test MSE: 0.31581413745880127
    * Zero-Rule Regressor MAE: 0.6715526580810547
    * Zero-Rule Regressor MSE: 0.5001956224441528

Experiment 5:



1. Values used:
    * Batch size: 64
    * Epochs: 15
    * GRU layers: 4
    * GRU layer size:
        * Layer 1: 100
        * Layer 2: 75
        * Layer 3: 50
        * Layer 4: 25
    * Dropout: 0.4
    * Dropout consistency: once after each GRU layer 
2. Results:
    * Test MAE: 0.6749730706214905
    * Test MSE: 0.5662340521812439
    * Zero-Rule Regressor MAE: 0.6715526580810547
    * Zero-Rule Regressor MSE: 0.5001956224441528

Experiment 6:



1. Values used:
    * Batch size: 64
    * Epochs: 15
    * GRU layers: 4
    * GRU layer size:
        * Layer 1: 100
        * Layer 2: 75
        * Layer 3: 50
        * Layer 4: 25
    * Dropout: 0.3
    * Dropout consistency: once after each GRU layer 
2. Results:
    * Test MAE: 0.14466577768325806
    * Test MSE: 0.03574395552277565
    * Zero-Rule Regressor MAE: 0.6715526580810547
    * Zero-Rule Regressor MSE: 0.5001956224441528