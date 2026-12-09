"""Each condition starts from the decoded original, never another edit."""
from io import BytesIO
from PIL import Image

CONDITIONS = ("baseline", "jpeg_95", "jpeg_75", "jpeg_50", "jpeg_25",
              "resize_75", "resize_50", "resize_25")


def transform(original, condition):
    image = original.convert("RGB")
    if condition == "baseline":
        return image.copy()
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition: " + condition)
    kind, amount = condition.split("_")
    if kind == "jpeg":
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=int(amount), subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    scale = int(amount) / 100
    size = tuple(max(1, round(dimension * scale)) for dimension in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)
