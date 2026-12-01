FastSurferCNN: download_checkpoints.py
======================================

`download_checkpoints.py` is a script to download the checkpoint files for all neural networks in FastSurfer. It can be used to install them for native installs or custom containers. FastSurfer automatically loads the checkpoints during the first run, if they do not exist.

For each checkpoint file, the script

1. checks existing checkpoints against the md5 checksums distributed with FastSurfer,
2. downloads missing checkpoints (or those with incorrect md5 checksums) from the official download mirrors, and
3. saves the downloaded checkpoint only after confirming its checksum; if no download matches, the script reports an error and leaves the existing file unchanged.

Full commandline interface of FastSurferCNN/download_checkpoints.py
-------------------------------------------------------------------
.. argparse::
    :module: FastSurferCNN.download_checkpoints
    :func: make_parser
    :prog: FastSurferCNN/download_checkpoints.py
