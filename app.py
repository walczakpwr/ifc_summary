import streamlit as st
import ifcopenshell
import ifcopenshell.util.element
import pandas as pd
import numpy as np
import plotly.express as px
import os

# --- KONFIGURACJA ---
st.set_page_config(page_title="IFC Wall Specialist Pro", layout="wide", page_icon="🏗️")

# --- FUNKCJE POMOCNICZE ---

def clean_wall_type(raw_name):
    """Usuwa ID z nazwy typu."""
    if not raw_name: return "Bez nazwy"
    if raw_name.count(':') > 1:
        parts = raw_name.split(':')
        if parts[-1].isdigit():
            return ":".join(parts[:-1])
    return raw_name

def get_basic_quantities(element):
    """Pobiera wolumen i grubość z Psets."""
    try:
        psets = ifcopenshell.util.element.get_psets(element)
        vol = 0.0
        width = 0.0
        for pset in psets.values():
            for k, v in pset.items():
                kl = k.lower()
                if isinstance(v, (int, float)):
                    if "volume" in kl: vol = max(vol, v)
                    if "width" in kl or "thickness" in kl: width = v
        return vol, width
    except:
        return 0.0, 0.0

# --- ALGORYTMY GEOMETRYCZNE ---

def get_points_from_loop(loop):
    points = []
    if loop.is_a("IfcPolyLoop"):
        for pt in loop.Polygon:
            coords = pt.Coordinates
            x = float(coords[0])
            y = float(coords[1])
            z = float(coords[2]) if len(coords) > 2 else 0.0
            points.append((x, y, z))
    return points

def get_points_from_curve(curve):
    points = []
    if curve.is_a("IfcPolyline"):
        for pt in curve.Points:
            coords = pt.Coordinates
            x = float(coords[0])
            y = float(coords[1])
            points.append((x, y))
    return points

def get_dims_from_profile(profile):
    if profile.is_a("IfcRectangleProfileDef"):
        return profile.XDim, profile.YDim
    if profile.is_a("IfcArbitraryClosedProfileDef") or profile.is_a("IfcArbitraryProfileDefWithVoids"):
        curve = profile.OuterCurve
        pts = get_points_from_curve(curve)
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return max(xs) - min(xs), max(ys) - min(ys)
    return 0, 0

def normalize_wall_dimensions(d1, d2, d3):
    """
    Inteligentnie zgaduje, który wymiar to grubość, a które to lico ściany.
    Zwraca (width_m, height_m, thickness_m).
    """
    # 1. Konwersja mm -> m (jeśli > 50)
    dims = [d1, d2, d3]
    dims_m = [d / 1000.0 if d > 50 else d for d in dims]
    
    # 2. Sortowanie: Najmniejszy to grubość
    dims_sorted = sorted(dims_m)
    thickness = dims_sorted[0]
    width = dims_sorted[1]
    height = dims_sorted[2]
    
    # Heurystyka: Jeśli "grubość" jest > 0.6m, to prawdopodobnie nie jest ściana tylko blok
    # Ale dla ścian prefabrykowanych (sandwich) może być ok.
    
    return width, height, thickness

def analyze_spatial_brep(element):
    """
    Analiza geometrii. Zwraca: openings, gross_area, thickness_m, (dim_w, dim_h)
    """
    if not element.Representation:
        return [], 0, 0, (0,0)

    faces = []
    items_to_process = []
    if element.Representation.Representations:
        for rep in element.Representation.Representations:
            items_to_process.extend(rep.Items)

    # Zmienne dla Extrusion
    ext_w = 0.0
    ext_h = 0.0
    ext_d = 0.0
    found_extrusion = False

    while items_to_process:
        item = items_to_process.pop(0)
        
        if item.is_a("IfcMappedItem"):
            source = item.MappingSource.MappedRepresentation
            items_to_process.extend(source.Items)
            continue
        
        if item.is_a("IfcBooleanClippingResult") or item.is_a("IfcBooleanResult"):
            items_to_process.append(item.FirstOperand)
            continue

        if item.is_a("IfcFacetedBrep"):
            shell = item.Outer
            for face in shell.CfsFaces:
                if len(face.Bounds) > 0:
                    loop = face.Bounds[0].Bound
                    pts = get_points_from_loop(loop)
                    if not pts: continue
                    
                    xs = [p[0] for p in pts]
                    zs = [p[2] for p in pts]
                    min_x, max_x = min(xs), max(xs)
                    min_z, max_z = min(zs), max(zs)
                    
                    # Pionowość w osi X (tolerancja 1.0)
                    is_vertical = all(abs(p[0] - xs[0]) < 1.0 for p in pts)
                    
                    faces.append({
                        'minX': min_x, 'maxX': max_x,
                        'minZ': min_z, 'maxZ': max_z,
                        'centerX': (min_x + max_x) / 2,
                        'is_vertical': is_vertical
                    })
        
        if item.is_a("IfcExtrudedAreaSolid"):
            w, h = get_dims_from_profile(item.SweptArea)
            d = item.Depth
            if w > 0 and h > 0:
                ext_w, ext_h, ext_d = w, h, d
                found_extrusion = True

    # --- WYNIKI ---

    # 1. BREP (Z oknami)
    if faces:
        all_min_x = min(f['minX'] for f in faces)
        all_max_x = max(f['maxX'] for f in faces)
        all_min_z = min(f['minZ'] for f in faces)
        all_max_z = max(f['maxZ'] for f in faces)

        # Wymiary surowe z Brepa (zazwyczaj mm)
        raw_w = all_max_x - all_min_x
        raw_h = all_max_z - all_min_z
        # Brep nie daje łatwo grubości (Y), ale nie potrzebujemy jej do powierzchni lica
        
        # Normalizacja
        w_m = raw_w / 1000.0 if raw_w > 50 else raw_w
        h_m = raw_h / 1000.0 if raw_h > 50 else raw_h
        
        gross_area = w_m * h_m
        
        # Otwory
        MARGIN = 50
        inner_faces = [f for f in faces if f['is_vertical'] and f['minX'] > (all_min_x + MARGIN) and f['maxX'] < (all_max_x - MARGIN)]
        inner_faces.sort(key=lambda f: f['centerX'])
        
        openings = []
        i = 0
        while i < len(inner_faces) - 1:
            f1 = inner_faces[i]
            f2 = inner_faces[i+1]
            if abs(f1['minZ'] - f2['minZ']) < 10 and abs((f1['maxZ'] - f1['minZ']) - (f2['maxZ'] - f2['minZ'])) < 10:
                width = abs(f2['centerX'] - f1['centerX'])
                height = abs(f1['maxZ'] - f1['minZ'])
                if width > 200:
                    win_w = width / 1000.0 if width > 50 else width
                    win_h = height / 1000.0 if height > 50 else height
                    cx = ((f1['centerX'] + f2['centerX'])/2)
                    cz = f1['minZ']
                    # Normalizujemy pozycję do metrów dla deduplikacji
                    openings.append({'w': win_w, 'h': win_h, 'area': win_w*win_h, 'x': cx/1000, 'z': cz/1000})
                    i += 1
            i += 1
            
        return openings, gross_area, 0, (w_m, h_m) # Thickness unknown from X-Z plane

    # 2. EXTRUSION (Bez okien, ale pewne wymiary)
    elif found_extrusion:
        # Tutaj używamy Smart Normalizacji
        width, height, thick = normalize_wall_dimensions(ext_w, ext_h, ext_d)
        gross_area = width * height
        return [], gross_area, thick, (width, height)

    return [], 0, 0, (0,0)


# --- UI ---

st.title("🏗️ Specjalista Ścian (Wersja v23)")
st.markdown("Kompletna analiza: **Smart Dimensions (Auto-Skalowanie)**.")

uploaded_file = st.file_uploader("Wgraj plik .IFC", type=['ifc'])

if uploaded_file:
    temp_path = "temp_model.ifc"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Analiza modelu..."):
        try:
            model = ifcopenshell.open(temp_path)
            assemblies = model.by_type("IfcElementAssembly")
            data_rows = []
            
            prog_bar = st.progress(0)
            total_items = len(assemblies)
            
            for idx, assembly in enumerate(assemblies):
                if total_items > 0:
                    prog_bar.progress(min((idx+1) / total_items, 1.0))
                
                name = assembly.Name if assembly.Name else "Bez nazwy"
                if not any(x in name.upper() for x in ["WALL", "SIENA", "PANEL", "ŚCIANA", "THERM", "BETON"]):
                    continue
                    
                clean_name = clean_wall_type(name)
                guid = assembly.GlobalId

                children = []
                try:
                    for rel in assembly.IsDecomposedBy:
                        children.extend(rel.RelatedObjects)
                except: pass
                
                if not children: continue

                # Analiza Warstw
                all_openings = []
                max_gross_area = 0.0
                total_vol = 0.0
                max_thick = 0.0
                dims_brutto = (0, 0)
                
                for child in children:
                    v, w = get_basic_quantities(child)
                    total_vol += v
                    
                    # Geometria
                    openings, gross, thick, dims = analyze_spatial_brep(child)
                    all_openings.extend(openings)
                    
                    # Jeśli mamy grubość geometryczną, użyj jej, jeśli nie - z właściwości
                    current_thick = thick if thick > 0 else w
                    if current_thick > max_thick: max_thick = current_thick
                    
                    # Szukamy największej powierzchni lica (to jest powierzchnia prefabrykatu)
                    if gross > max_gross_area:
                        max_gross_area = gross
                        dims_brutto = dims

                # Deduplikacja Otworów
                unique_windows = []
                for w in all_openings:
                    duplicate = False
                    for u in unique_windows:
                        # Tolerancja 15cm
                        if abs(w['x'] - u['x']) < 0.15 and abs(w['z'] - u['z']) < 0.15:
                            u['w'] = max(u['w'], w['w'])
                            u['h'] = max(u['h'], w['h'])
                            u['area'] = u['w'] * u['h']
                            duplicate = True
                            break
                    if not duplicate:
                        unique_windows.append(w)

                voids_area = sum(w['area'] for w in unique_windows)
                net_area = max(0, max_gross_area - voids_area)
                
                win_desc = "-"
                if unique_windows:
                    counts = {}
                    for w in unique_windows:
                        key = f"{w['w']:.2f}x{w['h']:.2f}"
                        counts[key] = counts.get(key, 0) + 1
                    win_desc = ", ".join([f"{v}szt. {k}m" for k, v in counts.items()])

                level = "?"
                try:
                    if assembly.ContainedInStructure:
                        level = assembly.ContainedInStructure[0].RelatingStructure.Name
                except: pass
                
                # Konwersja grubości na cm
                t_cm = max_thick / 10 if max_thick > 10 else max_thick * 100

                data_rows.append({
                    "GUID": guid,
                    "Nazwa": clean_name,
                    "Piętro": level,
                    "Wymiary (HxW)": f"{dims_brutto[1]:.2f}x{dims_brutto[0]:.2f}",
                    "Gr. [cm]": round(t_cm, 1),
                    "L. Okien": len(unique_windows),
                    "Opis Okien": win_desc,
                    "Brutto [m2]": round(max_gross_area, 2),
                    "Otwory [m2]": round(voids_area, 2),
                    "Netto [m2]": round(net_area, 2),
                    "Objętość [m3]": round(total_vol, 3)
                })

            prog_bar.empty()
            
            df = pd.DataFrame(data_rows)
            
            if not df.empty:
                c1, c2 = st.columns(2)
                lvl_filter = c1.multiselect("Filtruj Piętro", df["Piętro"].unique(), default=df["Piętro"].unique())
                type_filter = c2.multiselect("Filtruj Typ", df["Nazwa"].unique(), default=df["Nazwa"].unique())
                
                df_view = df[df["Piętro"].isin(lvl_filter) & df["Nazwa"].isin(type_filter)]

                st.markdown("### Podsumowanie")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Liczba Prefabrykatów", len(df_view))
                k2.metric("Suma Netto", f"{df_view['Netto [m2]'].sum():.2f} m²")
                k3.metric("Suma Betonu", f"{df_view['Objętość [m3]'].sum():.2f} m³")
                k4.metric("Suma Otworów", f"{df_view['Otwory [m2]'].sum():.2f} m²")

                st.dataframe(
                    df_view,
                    column_config={
                        "GUID": st.column_config.TextColumn("GUID", width="medium"),
                        "Netto [m2]": st.column_config.NumberColumn("Netto", format="%.2f"),
                        "Brutto [m2]": st.column_config.NumberColumn("Brutto", format="%.2f"),
                    },
                    use_container_width=True,
                    height=700,
                    hide_index=True
                )
                
                csv = df_view.to_csv(index=False).encode('utf-8')
                st.download_button("Pobierz Raport CSV", csv, "zestawienie_prefabrykatow.csv", "text/csv", type="primary")
            
            else:
                st.warning("Brak danych. Sprawdź czy plik zawiera prefabrykaty (IfcElementAssembly).")

        except Exception as e:
            st.error(f"Wystąpił błąd: {e}")
            
    if os.path.exists(temp_path):
        os.remove(temp_path)