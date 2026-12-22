import numpy as np
from mri import load_volume, get_slice, process_slice

def test_reference_and_processing():
    volume, spacing = load_volume()
    assert volume.ndim == 3 and all(s > 100 for s in volume.shape)
    assert all(s > 0 for s in spacing)
    for plane, axis in [('Sagittal',0),('Coronal',1),('Axial',2)]:
        image = get_slice(volume, plane, volume.shape[axis] // 2)
        result = process_slice(image, 1.0)
        assert result.dtype == np.uint8
        assert result.shape == image.shape and result.max() > 0

def test_upload_nifti_in_memory():
    import nibabel as nib
    import gzip
    from mri import read_uploaded_nifti
    image = nib.Nifti1Image(np.ones((5, 6, 7), dtype=np.float32), np.eye(4))
    data = read_uploaded_nifti(gzip.compress(image.to_bytes()), 'scan.nii.gz')
    assert data.shape == (5, 6, 7)
    assert data.mean() == 1
