"""Educational inspection of the MNI152 reference template, not clinical analysis."""
import numpy as np
from PIL import Image
from nilearn.datasets import load_mni152_template
from scipy.ndimage import gaussian_filter


def load_volume():
    image = load_mni152_template()
    return np.asarray(image.dataobj, dtype=np.float32), tuple(float(x) for x in image.header.get_zooms()[:3])


def get_slice(volume, plane, index):
    axes = {'Sagittal': 0, 'Coronal': 1, 'Axial': 2}
    if plane not in axes:
        raise ValueError('Unknown anatomical plane')
    axis = axes[plane]
    if not 0 <= index < volume.shape[axis]:
        raise ValueError('Slice index out of bounds')
    return np.rot90(np.take(volume, index, axis=axis))


def process_slice(slice_data, smoothing=0.0):
    arr = np.asarray(slice_data, dtype=np.float32)
    if smoothing:
        arr = gaussian_filter(arr, sigma=smoothing)
    positive = arr[arr > 0]
    if not positive.size:
        return np.zeros(arr.shape, dtype=np.uint8)
    high = float(np.percentile(positive, 99))
    return np.uint8(np.clip(arr / high, 0, 1) * 255) if high else np.zeros(arr.shape, dtype=np.uint8)


def display_image(slice_data, smoothing=0.0, width=650):
    image = Image.fromarray(process_slice(slice_data, smoothing))
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.BILINEAR)


def read_uploaded_nifti(content, filename):
    """Load a bounded 3-D NIfTI-1 image in memory, without writing data to disk."""
    import gzip
    import io
    import nibabel as nib
    limit = 150 * 1024 * 1024
    if len(content) > 40 * 1024 * 1024:
        raise ValueError('Compressed file exceeds 40 MB.')
    if filename.lower().endswith('.gz'):
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as stream:
            content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError('Uncompressed image exceeds 150 MB.')
    image = nib.Nifti1Image.from_bytes(content)
    if len(image.shape) != 3 or any(n < 2 or n > 512 for n in image.shape):
        raise ValueError('Expected a 3-D NIfTI-1 image with dimensions between 2 and 512.')
    data = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError('Image contains non-finite values.')
    # Standardize voxel axis orientation, not registration or resampling.
    canonical = nib.as_closest_canonical(image)
    return np.asarray(canonical.dataobj, dtype=np.float32)
