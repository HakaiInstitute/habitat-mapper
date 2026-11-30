"""Abstract image reader interface and implementations for multiple file formats."""

from __future__ import annotations

import zipfile
from abc import ABC, abstractmethod
from fnmatch import fnmatchcase
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np
import rasterio
from defusedxml.ElementTree import parse as parse_xml
from loguru import logger
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

if TYPE_CHECKING:
    from affine import Affine
    from rasterio.crs import CRS
    from rasterio.windows import Window

_FLOAT32_MAX = float(np.finfo(np.float32).max)


class ImageReader(ABC):
    """Abstract base class for reading image data in tiles."""

    @property
    @abstractmethod
    def height(self) -> int:
        """Height of the image in pixels."""
        pass

    @property
    @abstractmethod
    def width(self) -> int:
        """Width of the image in pixels."""
        pass

    @property
    @abstractmethod
    def num_bands(self) -> int:
        """Number of bands in the image."""
        pass

    @property
    @abstractmethod
    def dtype(self) -> str:
        """Data type of the image (e.g., 'uint8', 'uint16')."""
        pass

    @property
    def crs(self) -> object:
        """Coordinate Reference System of the image.

        Returns:
            CRS object or None for non-georeferenced data.
        """
        return None

    @property
    def transform(self) -> object:
        """Geospatial affine transform.

        Returns:
            Affine transform object or None for non-georeferenced data.
        """
        return None

    @property
    def profile(self) -> dict[str, object]:
        """Rasterio profile for writing a GeoTIFF the size of the image, at its location.

        Returns:
            The profile, which callers may change.
        """
        profile: dict[str, object] = {"driver": "GTiff", "height": self.height, "width": self.width}
        if self.crs is not None:
            profile["crs"] = self.crs
        if self.transform is not None:
            profile["transform"] = self.transform
        return profile

    @abstractmethod
    def read_window(
        self,
        window: Window,
        band_order: list[int] | None = None,
        boundless: bool = True,
        fill_value: int = 0,
    ) -> np.ndarray:
        """Read a rectangular window of data from the image.

        Args:
            window: Rasterio Window object specifying the region to read
            band_order: List of band indices (1-based) to read. If None, reads all bands in order
            boundless: If True, allows reading outside image bounds (padded with fill_value)
            fill_value: Value used for out-of-bounds pixels when boundless=True

        Returns:
            Numpy array of shape [bands, height, width] containing the image data
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the reader and release resources."""
        pass

    def __enter__(self) -> ImageReader:
        """Context manager entry.

        Returns:
            Self for use in with statement.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        """Context manager exit.

        Args:
            exc_type: Exception type if raised in context.
            exc_val: Exception value if raised in context.
            exc_tb: Exception traceback if raised in context.
        """
        self.close()


class TIFFReader(ImageReader):
    """Reader for GeoTIFF and standard TIFF files using Rasterio."""

    def __init__(
        self,
        file_path: str | Path,
        **kwargs: object,
    ) -> None:
        """Initialize TIFFReader.

        Args:
            file_path: Path to the TIFF file.
            **kwargs: Additional keyword arguments (ignored for compatibility).

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"TIFF file not found: {self.file_path}")

        self._src = rasterio.open(self.file_path)

    @property
    def height(self) -> int:
        """Height of the raster in pixels."""
        return self._src.height

    @property
    def width(self) -> int:
        """Width of the raster in pixels."""
        return self._src.width

    @property
    def num_bands(self) -> int:
        """Number of bands in the raster."""
        return self._src.count

    @property
    def dtype(self) -> str:
        """Data type of the raster."""
        return self._src.dtypes[0]

    @property
    def crs(self) -> object:
        """Coordinate Reference System of the raster.

        Returns:
            CRS object from rasterio dataset.
        """
        return self._src.crs

    @property
    def transform(self) -> object:
        """Geospatial affine transform of the raster.

        Returns:
            Affine transform object from rasterio dataset.
        """
        return self._src.transform

    @property
    def profile(self) -> dict[str, object]:
        """Full rasterio profile for the dataset, e.g. to keep its tiling in the output.

        Returns:
            A copy of the profile, which callers may change.
        """
        return dict(self._src.profile)

    def read_window(
        self,
        window: Window,
        band_order: list[int] | None = None,
        boundless: bool = True,
        fill_value: int = 0,
    ) -> np.ndarray:
        """Read a window of data from the TIFF file.

        Args:
            window: Rasterio Window object specifying the region to read.
            band_order: List of band indices (1-based) to read. If None, reads all bands.
            boundless: If True, allows reading outside image bounds.
            fill_value: Value used for out-of-bounds pixels.

        Returns:
            Numpy array of shape [bands, height, width].

        Raises:
            ValueError: If band_order has a band index the image doesn't have.
        """
        # A boundless read goes through a VRT built for each call, which takes about twice as long as a plain read, so
        # windows inside the image are read plainly. A plain read given a fill value fills the pixels the dataset's mask
        # hides, e.g. where a fourth band GDAL takes for alpha is 0, so the fill value goes only to boundless reads
        inside = (
            window.row_off >= 0
            and window.col_off >= 0
            and window.row_off + window.height <= self.height
            and window.col_off + window.width <= self.width
        )
        options: dict[str, object] = {"window": window}
        if boundless and not inside:
            options |= {"boundless": True, "fill_value": fill_value}

        if band_order is None:
            # Read all bands
            data = self._src.read(**options)
        else:
            # Validate band indices
            if any(b < 1 or b > self.num_bands for b in band_order):
                raise ValueError(
                    f"Band order {band_order} is invalid for image with {self.num_bands} bands. "
                    "Please specify band indices between 1 and the number of bands in the image (GDAL indexing)."
                )

            # Read selected bands in the specified order
            data = self._src.read(indexes=band_order, **options)

        return data

    def close(self) -> None:
        """Close the rasterio dataset."""
        if self._src is not None:
            self._src.close()


def _is_product_file(name: str) -> bool:
    """Check whether a file belongs to a product, rather than being one macOS added.

    macOS writes `._` stubs beside files on drives it doesn't format itself, and `__MACOSX` folders into zips it makes.
    The stubs match the band patterns, so they would be read instead of the bands.

    Returns:
        True if the file is part of the product.
    """
    parts = name.split("/")
    return not parts[-1].startswith("._") and "__MACOSX" not in parts


def _product_roots(names: list[str]) -> list[str]:
    """Find the folders, inside a zip, that hold a product's GRANULE folder.

    Returns:
        The folders, as paths inside the zip. An empty string is the zip's root.
    """
    return [
        "/".join(parts[: parts.index("GRANULE")])
        for parts in (name.split("/") for name in names if _is_product_file(name))
        if "GRANULE" in parts[:-1]
    ]


def is_safe_zip(path: Path) -> bool:
    """Check whether a path is a zip holding a Sentinel-2 .SAFE product, as they are downloaded.

    Only the zip's list of files is read, so this is quick even for large products.

    Returns:
        True if the path is a readable .zip with a GRANULE folder in it.
    """
    if not (path.is_file() and path.suffix.lower() == ".zip"):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(_product_roots(archive.namelist()))
    except (zipfile.BadZipFile, OSError):
        return False


class SafeProduct:
    """Files of a Sentinel-2 .SAFE product, in an extracted .SAFE folder or in the .zip it was downloaded as.

    Files are named by their path inside the product, e.g. `GRANULE/L2A_.../IMG_DATA/R10m/T09UXQ_..._B02_10m.jp2`.
    """

    def __init__(self, path: str | Path) -> None:
        """List the files of a product.

        Args:
            path: A .SAFE folder, or a .zip containing one.

        Raises:
            ValueError: If the path isn't a .SAFE product.
        """
        self.path = Path(path)
        self._zip = self.path.is_file()
        if self._zip and self.path.suffix.lower() != ".zip":
            raise ValueError(f"{self.path} isn't a Sentinel-2 .SAFE folder or a .zip of one.")
        if self._zip:
            try:
                with zipfile.ZipFile(self.path) as archive:
                    members = [name for name in archive.namelist() if not name.endswith("/")]
            except zipfile.BadZipFile:
                raise ValueError(
                    f"{self.path} can't be read as a zip. It may be damaged or only partly downloaded. "
                    "Try downloading it again."
                ) from None
            # Zips usually hold the .SAFE folder rather than its contents, so the product starts at the folder that
            # holds GRANULE
            roots = _product_roots(members)
            if not roots:
                raise ValueError(f"No GRANULE folder found in {self.path}. Is it a Sentinel-2 .SAFE zip?")
            root = min(roots, key=len)
            self._root = f"{root}/" if root else ""
            self._files = [
                m.removeprefix(self._root) for m in members if m.startswith(self._root) and _is_product_file(m)
            ]
        else:
            if not (self.path / "GRANULE").is_dir():
                raise ValueError(f"GRANULE directory does not exist in {self.path}. Please check your path.")
            self._root = ""
            self._files = [
                name
                for name in (p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())
                if _is_product_file(name)
            ]

    def __contains__(self, name: str) -> bool:
        """Check whether the product has a file.

        Returns:
            True if the file exists.
        """
        return name in self._files

    def find(self, pattern: str) -> str:
        """Find the first file matching a pattern, where * also matches across folders.

        Args:
            pattern: e.g. `GRANULE/*/IMG_DATA/*_B02_10m.jp2`.

        Returns:
            A path rasterio can open, including for files inside a zip.

        Raises:
            FileNotFoundError: If no file matches.
        """
        name = next((name for name in sorted(self._files) if fnmatchcase(name, pattern)), None)
        if name is None:
            raise FileNotFoundError(f"No file matching {pattern} in {self.path}")
        if self._zip:
            # GDAL reads files inside the zip without extracting it. The braces mark where the zip's path ends
            return f"/vsizip/{{{self.path.resolve().as_posix()}}}/{self._root}{name}"
        return str(self.path / name)

    def open(self, name: str) -> IO[bytes]:
        """Open a file of the product for reading.

        Returns:
            The open file, to be closed by the caller.
        """
        if self._zip:
            archive = zipfile.ZipFile(self.path)
            # The member keeps the archive's file open until it is closed itself
            member = archive.open(self._root + name)
            archive.close()
            return member
        return (self.path / name).open("rb")


class SAFEReader(ImageReader):
    """Reader for Sentinel-2 SAFE directory format.

    Reads L2A Sentinel-2 data directly from SAFE directories, or the .zip files they are downloaded as, without
    requiring extraction or pre-conversion to TIFF. Handles band resampling, data offset, and band selection.
    """

    def __init__(
        self,
        safe_dir_path: str | Path,
        **kwargs: object,
    ) -> None:
        """Initialize SAFEReader.

        Args:
            safe_dir_path: Path to the .SAFE directory containing Sentinel-2 L2A data, or a .zip containing one.
            **kwargs: Additional keyword arguments (ignored for compatibility).

        Raises ValueError, from SafeProduct, if the path isn't a .SAFE product.
        """
        self.safe_dir_path = Path(safe_dir_path)
        self._product = SafeProduct(self.safe_dir_path)

        # Determine data offset from metadata
        self._offset = self._get_data_offset()

        # Load band data
        self._stacked: np.ndarray | None = None
        self._crs: CRS | None = None
        self._transform: Affine | None = None
        self._load_band_data()

    def _get_data_offset(self) -> int:
        """Determine the data offset from SAFE metadata.

        Returns:
            Data offset value (0 or 1000 depending on processing baseline)
        """
        offset = 1000

        if "MTD_MSIL2A.xml" not in self._product:
            logger.warning("No MTD_MSIL2A.xml file found. Assuming data offset of 1000.")
            return offset

        try:
            with self._product.open("MTD_MSIL2A.xml") as metadata:
                tree = parse_xml(metadata)
            root = tree.getroot()
            pb = root.findtext(".//PROCESSING_BASELINE")
            if pb and float(pb) < 4:
                offset = 0
        except Exception as e:
            logger.warning(f"Could not parse metadata file: {e}. Assuming data offset of 1000.")

        return offset

    def _load_band_data(self) -> None:
        """Load Sentinel-2 bands and reproject to common resolution.

        Raises:
            ValueError: If required, Sentinel-2 bands cannot be found.
        """
        try:
            # Find band files (B02, B03, B04, B08 @ 10m, B05 @ 20m)
            band_02 = self._product.find("GRANULE/*/IMG_DATA/*_B02_10m.jp2")
            band_03 = self._product.find("GRANULE/*/IMG_DATA/*_B03_10m.jp2")
            band_04 = self._product.find("GRANULE/*/IMG_DATA/*_B04_10m.jp2")
            band_08 = self._product.find("GRANULE/*/IMG_DATA/*_B08_10m.jp2")
            band_05 = self._product.find("GRANULE/*/IMG_DATA/*_B05_20m.jp2")

            band_data: list[np.ndarray] = []
            for band_file in (band_02, band_03, band_04, band_08):
                with rasterio.open(band_file) as src:
                    band_data.append(src.read(1))
                    self._crs, self._transform = src.crs, src.transform
                    height, width = src.height, src.width

            # Resample 20m band (B05) onto the 10m grid
            with (
                rasterio.open(band_05) as src,
                WarpedVRT(
                    src,
                    crs=self._crs,
                    transform=self._transform,
                    width=width,
                    height=height,
                    resampling=Resampling.nearest,
                ) as vrt,
            ):
                band_data.append(vrt.read(1))

            stacked = np.stack(band_data)
            del band_data

            # Apply data offset
            if self._offset > 0:
                stacked = (stacked.astype(np.int32) - self._offset).clip(0).astype(np.uint16)

            self._stacked = stacked
        except FileNotFoundError as e:
            raise ValueError(f"Could not find required Sentinel-2 bands in {self.safe_dir_path}") from e

    @property
    def height(self) -> int:
        """Height of the image in pixels.

        Returns:
            Height in pixels.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return int(self._stacked.shape[1])

    @property
    def width(self) -> int:
        """Width of the image in pixels.

        Returns:
            Width in pixels.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return int(self._stacked.shape[2])

    @property
    def num_bands(self) -> int:
        """Number of bands.

        Returns:
            Number of bands.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return int(self._stacked.shape[0])

    @property
    def dtype(self) -> str:
        """Data type of the image.

        Returns:
            Data type string.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return str(self._stacked.dtype)

    @property
    def crs(self) -> object:
        """Coordinate Reference System of the image.

        Returns:
            CRS object.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return self._crs

    @property
    def transform(self) -> object:
        """Geospatial affine transform.

        Returns:
            Affine transform object.

        Raises:
            RuntimeError: If band data has not been loaded.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")
        return self._transform

    def read_window(
        self,
        window: Window,
        band_order: list[int] | None = None,
        boundless: bool = True,
        fill_value: int = 0,
    ) -> np.ndarray:
        """Read a window of data from the stacked SAFE bands.

        Args:
            window: Rasterio Window object specifying the region to read.
            band_order: List of band indices (1-based) to read.
            boundless: If True, pads with fill_value for out-of-bounds regions.
            fill_value: Value used for padding.

        Returns:
            Numpy array of shape [bands, height, width].

        Raises:
            RuntimeError: If band data has not been loaded.
            IndexError: If window is outside image bounds when boundless=False.
            ValueError: If band_order has a band index the image doesn't have.
        """
        if self._stacked is None:
            raise RuntimeError("Band data not loaded")

        # Extract the requested window from the stacked bands
        row_start = window.row_off
        row_end = window.row_off + window.height
        col_start = window.col_off
        col_end = window.col_off + window.width

        # Handle boundless reading by padding if necessary
        img_height = self.height
        img_width = self.width

        if boundless:
            # Start from the fill value, then copy in whatever part of the image the window covers
            data = np.full((self.num_bands, window.height, window.width), fill_value, dtype=self._stacked.dtype)
            rows = slice(max(0, row_start), min(img_height, row_end))
            cols = slice(max(0, col_start), min(img_width, col_end))
            if rows.start < rows.stop and cols.start < cols.stop:
                into_rows = slice(rows.start - row_start, rows.stop - row_start)
                into_cols = slice(cols.start - col_start, cols.stop - col_start)
                data[:, into_rows, into_cols] = self._stacked[:, rows, cols]
        else:
            # Strict bounds checking
            if row_start < 0 or row_end > img_height or col_start < 0 or col_end > img_width:
                raise IndexError(f"Window {window} is outside image bounds ({img_height}x{img_width})")
            data = self._stacked[:, row_start:row_end, col_start:col_end]

        # Handle band ordering
        if band_order is not None:
            # Validate band indices
            if any(b < 1 or b > self.num_bands for b in band_order):
                raise ValueError(
                    f"Band order {band_order} is invalid for image with {self.num_bands} bands. "
                    "Please specify band indices between 1 and the number of bands in the image (GDAL indexing)."
                )
            # Reorder bands (convert from 1-based to 0-based indexing)
            band_indices = [b - 1 for b in band_order]
            data = data[band_indices, :, :]

        return data

    def close(self) -> None:
        """Close the reader and release resources."""
        self._stacked = None
