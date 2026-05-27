import numpy as np
import h5py
import os
import sys

def npy_to_hdf5(directory):
    # Ensure the directory exists
    if not os.path.exists(directory):
        print(f"Directory {directory} does not exist.")
        return

    # List all .npy files in the directory
    npy_files = [f for f in os.listdir(directory) if f.endswith('.npy')]

    # If no .npy files found
    if not npy_files:
        print("No .npy files found in the directory.")
        return

    # Convert each .npy file to .hdf5 format
    for npy_file in npy_files:
        npy_path = os.path.join(directory, npy_file)
        array = np.load(npy_path)
        
        hdf5_filename = npy_file.replace(".npy", ".h5")
        hdf5_path = os.path.join(directory, hdf5_filename)
        
        with h5py.File(hdf5_path, 'w') as hf:
            hf.create_dataset('data', data=array)
        
        print(f"Converted {npy_file} to {hdf5_filename}.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script_name.py <directory_path>")
    else:
        directory = sys.argv[1]
        npy_to_hdf5(directory)

