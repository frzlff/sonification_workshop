# iOCT sonification using physics-based sound modelling

## Data Format

Expected classes:

0: Background
1: Needle
2: ILM
3: RPE

## Variants and how to use them

### Physics-based IOCT Sonification

To run the sonification, use the code

```
    python ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

This script parses the ioct images. In order to produce audio, you have to run the Processing project. In order to run things smoothly when launching the script above, [this project](../processing_sonobox) needs to be compiled and its path needs to be added here [here](./scripts/simulator_script.sh) 

If no segmentation masks exist, it will use a segmentation network to obtain masks from the bscans.

### (ROS) Physics-based IOCT Sonification

To run the sonification, use the code

```
    python ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

You might have to mock up the ROS publisher to stream images into the 
sonification system. An example can be found [here](./scripts/ros_pub.sh)

```
    python ros_ioct_sonification.py
```

### Distance based sonification

To run the sonification, use the code

```
    python distance_ioct_sonification.py /path/to/sequence
```

This sonification uses supercollider as the audio engine, so we need 
to initialize a supercollider server with the following [file](dist_sonification_main.scd). The pulse and frequency of the sonification are controlled through ocs messages. A supriya version is also available [here](dist_sonification_main.py) which is an api for supercollider in python, if it is preferred.