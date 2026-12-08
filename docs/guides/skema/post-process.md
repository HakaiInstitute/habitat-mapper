# Post-Processing SKeMa Output

SKeMa produces a binary GeoTIFF where `1` = kelp and `0` = background. This guide covers
converting that raster to polygons, trimming it to suitable kelp habitat with the BC Kelp Zone,
and optionally removing false positives caused by subtidal eelgrass beds.

## Step 1: Vectorize the Raster

=== "ArcGIS Pro"

    1. Load the output `.tif` in ArcGIS Pro
    2. Open the **Geoprocessing** panel and run **Raster to Polygon**:
        - **Input raster**: your kelp output `.tif`
        - **Field**: `Value`
        - Uncheck **Simplify polygons** for maximum accuracy
    3. Delete polygons where `gridcode = 0` (background class) from the attribute table

=== "QGIS"

    1. Load the output `.tif` in QGIS
    2. From the menu, go to **Raster → Conversion → Polygonize (Raster to Vector)**:
        - **Input layer**: your kelp output `.tif`
        - **Name of the field to create**: `value`
    3. Delete features where `value = 0` (background class) using **Select by Expression**,
       then **Delete Selected Features**

## Step 2: Apply the BC Kelp Zone

SKeMa can flag pixels outside the depths and substrates where kelp actually grows. The BC Kelp
Zone is a polygon layer defining suitable kelp habitat along the BC coast. Clip your kelp
polygons to this zone to remove predictions that fall outside it.

!!! note "Data availability"

    The BC Kelp Zone will be published as a DOI layer on Borealis. Until it is available,
    contact Stephen Phillips at [srp@uvic.ca](mailto:srp@uvic.ca) for a copy.

=== "ArcGIS Pro"

    1. Load your kelp polygon layer and the BC Kelp Zone layer into the same map
    2. Open the **Geoprocessing** panel and run the **Clip** tool:
        - **Input Features**: your kelp polygons
        - **Clip Features**: BC Kelp Zone
        - **Output Feature Class**: `kelp_clipped`
    3. Inspect the output to confirm predictions outside the zone have been removed

=== "QGIS"

    1. Load your kelp polygon layer and the BC Kelp Zone layer
    2. Go to **Vector → Geoprocessing Tools → Clip**:
        - **Input layer**: your kelp polygons
        - **Overlay layer**: BC Kelp Zone
        - **Clipped**: save as `kelp_clipped.shp`
    3. Inspect the output to confirm predictions outside the zone have been removed

!!! tip

    Clip before removing small polygons. Clipping can split polygons along the zone boundary
    and leave small fragments, which Step 3 cleans up.

## Step 3: Remove Small Polygons

Isolated predictions of a single pixel are almost always noise. Delete polygons with an area
below your minimum mapping unit (a threshold of **100 m²** works well for 10 m Sentinel-2 data).

=== "ArcGIS Pro"

    Use **Select by Attributes** to select features where `Shape_Area < 100`, then delete them.

=== "QGIS"

    Use **Select by Expression** with `$area < 100`, then **Delete Selected Features**.

## Step 4: Optional — Remove Potential Subtidal Eelgrass

Kelp predictions overlapping eelgrass (*Zostera marina*) beds are typically false positives.
Eelgrass occupies similar shallow depths to kelp, and the model can confuse dense eelgrass
patches when viewed from satellite. A potential subtidal eelgrass polygon layer for British
Columbia can be used to erase overlapping kelp predictions.

!!! note "Data availability"

    The potential subtidal eelgrass layer will be published as a DOI layer on Borealis. Until it
    is available, contact Stephen Phillips at [srp@uvic.ca](mailto:srp@uvic.ca) for a copy.

=== "ArcGIS Pro"

    1. Load your kelp polygon layer and the potential subtidal eelgrass layer into the same map
    2. Open the **Geoprocessing** panel and run the **Erase** tool:
        - **Input Features**: your kelp polygons
        - **Erase Features**: potential subtidal eelgrass polygons
        - **Output Feature Class**: `kelp_no_eelgrass`
    3. Inspect the output to confirm eelgrass areas have been removed
    4. Repeat Step 3 to remove any small fragments left by the erase

=== "QGIS"

    1. Load your kelp polygon layer and the potential subtidal eelgrass layer
    2. Go to **Vector → Geoprocessing Tools → Difference**:
        - **Input layer**: your kelp polygons
        - **Overlay layer**: potential subtidal eelgrass polygons
        - **Difference**: save as `kelp_no_eelgrass.shp`
    3. Inspect the output to confirm eelgrass areas have been removed
    4. Repeat Step 3 to remove any small fragments left by the difference

## Step 5: Export

Export the final layer as a shapefile or GDB feature class with an appropriate name. That's it!
