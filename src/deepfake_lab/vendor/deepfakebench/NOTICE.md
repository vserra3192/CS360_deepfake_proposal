# DeepfakeBench attribution

Selected source from https://github.com/SCLBD/DeepfakeBench at revision
`f188b1c105465e2e5377eb536a95022ae0e4522d`.

Copyright (c) 2023, CUHK(SZ). Authors credited in the source include Zhiyuan Yan.
Licensed under Creative Commons Attribution-NonCommercial 4.0 International;
see the accompanying LICENSE for terms and warranty disclaimer.

- `xception.py`: `training/networks/xception.py`; removed registry import/decorator.
- `efficientnetb4.py`: `training/networks/efficientnetb4.py`; removed registry import/decorator.
- `alignment.py`: `get_keypts` and `extract_aligned_face_dlib` from
  `preprocessing/preprocess.py`; added standalone imports and replaced imutils'
  landmark conversion with equivalent NumPy construction.

Network layers, forward computations, alignment template and interpolation were
retained. Upstream Xception also credits the FaceForensics implementation.
Changes made for the CS360 project on December 10, 2026. No upstream endorsement
is implied. The rest of this repository does not acquire a blanket license from
this notice; these terms apply to the included DeepfakeBench material.
