"""Interactive map of decoded tracks and their credible regions (GeoViews / Bokeh).

:py:func:`plot_credible_tracks` draws one or more collections of
:py:func:`pangeo_fish.credible_region.credible_track_layers` on one map: the track
(a dot per time step), the date labels and the region of each labelled day, as in
:py:func:`pangeo_fish.credible_region.plot_credible_track`. Several collections (the
same tag with several ocean models, for example) are drawn on top of each other; a
click on a legend entry hides or shows everything of that collection.

The data stay in longitude and latitude (``cartopy.crs.PlateCarree``); GeoViews projects
them to Web Mercator, the projection of the background tiles, when the Bokeh figure is
built. The module needs ``numpy``, ``pandas``, ``holoviews``, ``geoviews`` and
``cartopy`` (no grid library), so the collections can be computed where the run is and
drawn elsewhere. Drawing them in a browser with Pyodide has not been tried: cartopy,
shapely and pyproj are in the Pyodide distribution and geoviews is pure Python, but
nothing here was run in a browser.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

__all__ = ["plot_credible_tracks", "read_layers", "hide_on_click"]

#: Colours of the collections, in order (no green).
COLLECTION_COLOURS = ["#1f2d6b", "#e0457b", "#f28e2b", "#6fb1e0"]

#: Gap between a date label and its dot, in screen pixels (so it holds at any zoom).
LABEL_OFFSET_PIXELS = 6


def _offset_labels(plot, element):
    """Bokeh hook: move the date labels a few pixels up and to the right of their dots."""
    glyph = plot.handles["glyph"]
    glyph.x_offset = LABEL_OFFSET_PIXELS
    glyph.y_offset = LABEL_OFFSET_PIXELS


def read_layers(source):
    """A collection from a GeoJSON text, a path or a file object (or a ``dict``, unchanged)."""
    if isinstance(source, dict):
        return source
    if hasattr(source, "read"):
        return json.load(source)
    text = str(source)
    if text.lstrip().startswith("{"):
        return json.loads(text)
    with open(text) as f:
        return json.load(f)


def hide_on_click(plot, element):
    """Bokeh hook: a click on a legend entry hides or shows all the glyphs of that label.

    HoloViews makes one legend entry per label but ties it to one glyph only; the hook
    ties it to every glyph drawn with the label (line, dots, date labels, regions).
    """
    groups = {}
    for sub in getattr(plot, "subplots", {}).values():
        handles = getattr(sub, "handles", {})
        renderer = handles.get("glyph_renderer")
        label = getattr(getattr(sub, "hmap", None), "last", None)
        label = getattr(label, "label", None)
        if renderer is not None and label:
            groups.setdefault(label, []).append(renderer)
    for legend in plot.state.legend:
        legend.click_policy = "hide"
        for item in legend.items:
            label = getattr(item.label, "value", None)
            if label in groups:
                item.renderers = groups[label]


def _steps(layers):
    rows = [
        {
            **f["properties"],
            "lon": f["geometry"]["coordinates"][0],
            "lat": f["geometry"]["coordinates"][1],
        }
        for f in layers["features"]
        if f["properties"].get("kind") == "step"
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["time"] = pd.to_datetime(frame["time"])
    frame["when"] = frame["time"].dt.strftime("%Y-%m-%d %H:%M")
    if "area_km2" not in frame:
        frame["area_km2"] = np.nan
    frame["area"] = frame["area_km2"].round(1)
    return frame


def _polygons(layers):
    """Region outlines (longitude, latitude) as polygon dicts (one per part, with its holes)."""
    out = []
    for f in layers["features"]:
        props = f["properties"]
        if props.get("kind") != "region":
            continue
        geom = f["geometry"]
        parts = (
            geom["coordinates"]
            if geom["type"] == "MultiPolygon"
            else [geom["coordinates"]]
        )
        for rings in parts:
            lon, lat = np.asarray(rings[0], dtype="float64").T[:2]
            holes = [np.asarray(r, dtype="float64")[:, :2] for r in rings[1:]]
            out.append(
                {
                    "lon": lon,
                    "lat": lat,
                    "holes": [holes],
                    "date": props["label"],
                    "colour": props["colour"],
                }
            )
    return out


def plot_credible_tracks(
    layers,
    *,
    colour_by=None,
    colours=None,
    release=None,
    recapture=None,
    tiles="https://tile.openstreetmap.org/{Z}/{X}/{Y}.png",
    width=900,
    height=600,
    title=None,
):
    """One interactive map of one or more collections of
    :py:func:`pangeo_fish.credible_region.credible_track_layers`.

    Drawn for each collection: the track line, a small dot per time step (hover: date,
    time, area of the region), a larger dot with the date on the labelled days, and the
    region of each labelled day (hover: its date). Mouse wheel zooms, a legend click
    hides or shows a collection.

    Parameters
    ----------
    layers : dict, str or mapping of name to dict or str
        One collection, or several by name (e.g. ``{"IBI": ..., "NWS": ...}``). A
        collection is a ``dict`` or anything :py:func:`read_layers` reads.
    colour_by : {"date", "collection"}, optional
        ``"date"``: the navy-pink-orange colours of the dates, as in
        :py:func:`pangeo_fish.credible_region.plot_credible_track`; ``"collection"``: one
        colour per collection. Default: ``"date"`` for one collection, else
        ``"collection"``.
    colours : list of str, optional
        Colours of the collections (default :py:data:`COLLECTION_COLOURS`).
    release, recapture : (lon, lat), optional
        Drawn as an orange triangle and a pink star.
    tiles : str or None
        URL of the background tiles; ``None`` draws none.
    width, height : int
    title : str, optional

    Returns
    -------
    holoviews.Overlay
    """
    import cartopy.crs as ccrs
    import geoviews as gv
    import holoviews as hv

    crs = ccrs.PlateCarree()
    kdims = ["lon", "lat"]
    if isinstance(layers, dict) and layers.get("type") == "FeatureCollection":
        layers = {layers["properties"].get("name") or "track": layers}
    elif not isinstance(layers, dict):
        layers = {"track": layers}
    layers = {name: read_layers(v) for name, v in layers.items()}
    if colour_by is None:
        colour_by = "date" if len(layers) == 1 else "collection"
    colours = list(colours or COLLECTION_COLOURS)

    elements = []
    hover = [("", "@name"), ("time", "@when"), ("region (km²)", "@area")]
    for i, (name, coll) in enumerate(layers.items()):
        own = colours[i % len(colours)]
        steps = _steps(coll)
        if steps.empty:
            continue
        steps["name"] = name
        steps["c"] = steps["colour"] if colour_by == "date" else own
        polys = _polygons(coll)
        if polys:
            for p in polys:
                p["c"] = p["colour"] if colour_by == "date" else own
            elements.append(
                gv.Polygons(
                    polys, kdims=kdims, vdims=["date", "c"], crs=crs, label=name
                ).opts(
                    color="c",
                    line_color="c",
                    fill_alpha=0.12,
                    line_alpha=0.8,
                    line_width=1,
                    tools=["hover"],
                    hover_tooltips=[("region", "@date")],
                )
            )
        elements.append(
            gv.Path(
                [steps[["lon", "lat"]].to_numpy()], kdims=kdims, crs=crs, label=name
            ).opts(
                color=own if colour_by == "collection" else "#7f7f7f", line_width=1.5
            )
        )
        vdims = ["name", "when", "area", "c"]
        elements.append(
            gv.Points(steps, kdims=kdims, vdims=vdims, crs=crs, label=name).opts(
                color="c", size=3, alpha=0.6, tools=["hover"], hover_tooltips=hover
            )
        )
        labelled = steps[steps["label"] != ""]
        if not labelled.empty:
            elements.append(
                gv.Points(labelled, kdims=kdims, vdims=vdims, crs=crs, label=name).opts(
                    color="c",
                    size=9,
                    line_color="white",
                    tools=["hover"],
                    hover_tooltips=hover,
                )
            )
            text = labelled.assign(text=labelled["label"])
            elements.append(
                gv.Labels(
                    text, kdims=kdims, vdims=["text", "c"], crs=crs, label=name
                ).opts(
                    text_color="c",
                    text_font_size="9pt",
                    text_font_style="bold",
                    text_align="left",
                    text_baseline="bottom",
                    hooks=[_offset_labels],
                )
            )
    for pos, label, colour, marker in (
        (release, "release", "#f28e2b", "triangle"),
        (recapture, "recapture", "#e0457b", "star"),
    ):
        if pos is not None and np.all(np.isfinite(pos)):
            elements.append(
                gv.Points(([pos[0]], [pos[1]]), kdims=kdims, crs=crs, label=label).opts(
                    color=colour, size=13, marker=marker, line_color="black"
                )
            )
    overlay = hv.Overlay(elements)
    if tiles:
        overlay = gv.WMTS(tiles, name="tiles") * overlay
    mass = next(iter(layers.values()))["properties"].get("mass")
    pct = f"{mass:.0%} " if mass else ""
    return overlay.opts(
        width=width,
        height=height,
        xaxis=None,
        yaxis=None,
        hooks=[hide_on_click],
        legend_position="top_left",
        active_tools=["wheel_zoom"],
        title=title
        or f"Track (dot per step), date and {pct}region on the labelled days;"
        " click the legend to hide",
    )
