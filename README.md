# Reservoir computing with an a-Ga₂O₃ UV-C phototransistor

This repository provides model parameters for the device operated at 90 µW/cm² (15 mA) and 1 Hz, along with the code to run the model and evaluate it.

## Files

- model.py: Device model. Run it with the provided parameters to get input/output behaviour.
- ipc.py: Computes information processing capacity (IPC) of varying degrees from the input/output data.
- sliding_window.py: Task performance evaluation.
- classification.py: Task performance evaluation.

## Workflow

1. Run model.py with the provided parameters to generate input and output data.
2. Use that data in ipc.py to compute IPCs of varying degrees.
3. Run sliding_window.py and classification.py to obtain task performance.
