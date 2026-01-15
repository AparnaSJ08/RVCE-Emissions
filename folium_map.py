import base64
import folium
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO


def meters_to_degrees(meters: float) -> float:
    return meters / 111000.0


def create_map(lat: float, lon: float, lst_array: np.ndarray, anomaly_indices: np.ndarray, radius_m: int = 300):
    m = folium.Map(location=[lat, lon], zoom_start=17, control_scale=True)

    # If array empty
    if lst_array is None or np.all(~np.isfinite(lst_array)):
        folium.Marker([lat, lon], tooltip="No LST data available").add_to(m)
        return m

    # Create image plot
    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    ax.axis('off')

    # handle degenerate case where image is 1x1
    h, w = lst_array.shape
    if h == 0 or w == 0:
        folium.Marker([lat, lon], tooltip="Empty LST array").add_to(m)
        return m

    im = ax.imshow(lst_array, cmap='hot', vmin=np.nanmin(lst_array), vmax=np.nanmax(lst_array))

    if hasattr(anomaly_indices, '__len__') and len(anomaly_indices):
        yy, xx = np.unravel_index(anomaly_indices, lst_array.shape)
        ax.scatter(xx, yy, s=6, alpha=0.7, linewidths=0, marker='o', c='cyan')

    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')

    img_url = f"data:image/png;base64,{encoded}"

    # compute bounds from radius
    span_deg = meters_to_degrees(radius_m)
    bounds = [[lat - span_deg, lon - span_deg], [lat + span_deg, lon + span_deg]]

    folium.raster_layers.ImageOverlay(image=img_url, bounds=bounds, opacity=0.75, interactive=False).add_to(m)

    folium.Marker([lat, lon], tooltip="Selected Department", icon=folium.Icon(color='red', icon='building', prefix='fa')).add_to(m)

    return m
