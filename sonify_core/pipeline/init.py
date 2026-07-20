"""
Sound-model config bootstrap: builds the JSON config SonoBox reads (node
grid geometry, driver/listener node names) from a segmentation-classified
patch grid.

Note the two entry points share state through a fixed path,
`/tmp/son_config.json`, rather than a return value:
`sound_model_config_init` writes it, `add_ILM_RPE_drivers` reads-modifies-
writes it. Call them in that order (as
BaseIOCTSonification.initialize_sound_model_setup does) for one session at a
time — concurrent sessions in the same process would race on this file.
"""
import json
from pathlib import Path

import numpy as np

TEMPLATE_PATH = Path(__file__).parents[1] / Path('sonification_configs/template.json')


def compute_listeners(classes_per_patch, target_classes=[2, 3]):
    """
    Pick listener node names near class transitions (into `target_classes`,
    e.g. ILM/RPE) plus two bottom-corner fallbacks, deduplicated in order.
    """
    H, W = classes_per_patch.shape
    listeners = []

    # Find horizontal interfaces (transitions between classes in rows)
    for row in range(H - 1):
        for col in [1,W-2]:
            current_class = classes_per_patch[row, col]
            next_class = classes_per_patch[row + 1, col]

            # Check if there's a transition between target classes
            if (next_class in target_classes and current_class != next_class):
                # Place listener at the interface (between current and next column)
                interface_col = col
                listeners.append(f"m_{interface_col}_{row}_0")

    # If no interfaces found, fallback to edge positions
    # listeners.append(f"m_{1}_{H//2}_0")  # Left edge, middle
    # listeners.append(f"m_{W-2}_{H//2}_0")  # Right edge, middle

    # # Add corner listeners as before
    listeners.append(f"m_{W-2}_{H-1}_0")
    listeners.append(f"m_{1}_{H-1}_0")

    # Remove duplicates while preserving order
    seen = set()
    unique_listeners = []
    for listener in listeners:
        if listener not in seen:
            seen.add(listener)
            unique_listeners.append(listener)

    return unique_listeners

def sound_model_config_init(ROI, frame_roi, seg_roi, num_nodes_x=16, num_nodes_y=16, classes=None):
    """
        Initialize sound model configuration
        based on ROI and image patch.

        Returns config and processed means/stds matrices for grid geometry
    """
    classes_per_patch = classes.reshape((num_nodes_y, num_nodes_x))
    config = json.load(open(TEMPLATE_PATH, 'r'))
    config["model"] = "3D"
    config['geometry']['numLayers'] = 1
    config['geometry']['dy'] = num_nodes_y
    config['geometry']['dx'] = num_nodes_x
    config["geometry"]["numNodesPerLayer"] = [num_nodes_y]
    config['geometry']['dz'] = 1
    config["sonification_set_up"]["drivers"] = [f"m_{num_nodes_x // 2}_{i}_0" for i in range(num_nodes_y)]
    # Assign one listener every 3 nodes in a column
    config["sonification_set_up"]["listeners"] = list(reversed(compute_listeners(classes_per_patch)))
    config["geometry"]["distance"] = 3.2
    config["global_friction"] = 0.08

    # frame_roi to grayscale
    frame_roi = (frame_roi - frame_roi.min()) / (frame_roi.max() - frame_roi.min() + 1e-6)
    if len(frame_roi.shape) == 3:
        # rescale from 0 to 1
        frame_roi = np.mean(frame_roi, axis=-1)

    # Break ROI and segROI into patches so we have matrices (num_nodes_x, num_nodes_y, patch)
    # # TODO: Currently Not using patch info, we can use to remap to other param SPACE
    ROI_patches = np.reshape(frame_roi, (num_nodes_y, num_nodes_x, -1))
    seg_patches = np.reshape(seg_roi,   (num_nodes_y, num_nodes_x, -1))

    means = ROI_patches.mean(axis=(2))
    stds = ROI_patches.std(axis=(2)) + 1e-6  # avoid division by zero

    save_config(config, '/tmp/son_config.json')

    print("Initialized sonification config and geometry.")
    print(f"Path: /tmp/son_config.json")
    print(f"Source: /tmp/son_source.npy")

    return config, means, stds

def add_ILM_RPE_drivers(ilm_bound, rpe_bound, num_nodes_x, num_nodes_y, include_retina_in_ilm_rpe_drivers=False):
    """
    Add ILM/RPE OSC driver node names (and, if requested, every retina row
    between them) to the config `sound_model_config_init` already wrote to
    `/tmp/son_config.json`, at node-row indices `ilm_bound`/`rpe_bound` (from
    BaseIOCTSonification.find_layer_bounds).
    """
    config = json.load(open('/tmp/son_config.json', 'r'))
    config["sonification_set_up"]["drivers_ilm"] = [f"m_{0}_{ilm_bound}_{0}", f"m_{num_nodes_x-1}_{ilm_bound}_{0}"]
    if include_retina_in_ilm_rpe_drivers:
        for i in range(ilm_bound, rpe_bound):
            config["sonification_set_up"]["drivers_ilm"].append(f"m_{0}_{i}_{0}")
            config["sonification_set_up"]["drivers_ilm"].append(f"m_{num_nodes_x-1}_{i}_{0}")
    config["sonification_set_up"]["drivers_rpe"] = [f"m_{0}_{rpe_bound}_{0}", f"m_{num_nodes_x-1}_{rpe_bound}_{0}"]
    save_config(config, '/tmp/son_config.json')


def save_config(config, path):
    """Write a sound-model config dict to `path` as pretty-printed JSON."""
    with open(path, 'w') as f:
        json.dump(config, f, indent=4)
