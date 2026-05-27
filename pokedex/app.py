import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import glob

# ==========================================
# ⚙️ CONFIGURATION DES CHEMINS (VARIABLES)
# ==========================================
# On définit les DEUX datasets
DATASET_GEANT = os.environ.get("DATASET_GEANT", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/dataset_final/PokemonData_Geant")
DATASET_ELITE = os.environ.get("DATASET_ELITE", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/dataset/pokemon1/PokemonData")

MODEL_PATHS = {
    "V4 - MobileNet (Rapide - 180px)": os.environ.get("MODEL_V4_PATH", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/checkpoints_v4_phase2/cp_v4-37.keras"),
    "V5 - Anti-Overfit (Robuste - 180px)": os.environ.get("MODEL_V5_PATH", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/checkpoints_v5_phase2/cp_v5-60.keras"),
    "V6 - ResNet50V2 (Expert - 224px)": os.environ.get("MODEL_V6_PATH", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/checkpoints_v6_phase2/cp_v6-30.keras"),
    "V6 Bis - ResNet50V2 (Élite - 512px)": os.environ.get("MODEL_V6_BIS_PATH", "/home/ranelden/workspace/code_/python_bazard/pokemon_ia/checkpoints_v6_bis_phase2/cp_v6_bis-52.keras")
}

# ==========================================
# 🧠 FONCTIONS EN CACHE (Pour la vitesse)
# ==========================================
@st.cache_data
def get_pokemon_classes(dataset_path):
    """Lit les dossiers du dataset pour récupérer les noms des Pokémon automatiquement."""
    try:
        classes = sorted(os.listdir(dataset_path))
        return [c for c in classes if os.path.isdir(os.path.join(dataset_path, c))]
    except FileNotFoundError:
        return []

@st.cache_resource
def load_selected_model(model_path):
    """Charge le modèle IA en mémoire."""
    return tf.keras.models.load_model(model_path, safe_mode=False)

def get_example_image(dataset_path, class_name):
    """Va chercher la première image disponible du Pokémon dans le dataset."""
    class_dir = os.path.join(dataset_path, class_name)
    if os.path.exists(class_dir):
        images = glob.glob(os.path.join(class_dir, "*.*"))
        if images:
            return images[0] # Renvoie la première image trouvée
    return None

# ==========================================
# 🎨 INTERFACE UTILISATEUR STREAMLIT
# ==========================================
st.set_page_config(page_title="Pokédex IA", page_icon="⚡", layout="centered")

st.title("⚡ Pokédex IA - Reconnaissance Visuelle")
st.write("Uploadez la photo ou le dessin d'un Pokémon, l'Intelligence Artificielle devinera de qui il s'agit !")

# --- SIDEBAR : RÉGLAGES ---
with st.sidebar:
    st.header("⚙️ Paramètres de l'IA")
    selected_model_name = st.selectbox("Choisissez le \"cerveau\" de l'IA :", list(MODEL_PATHS.keys()))
    
    # Déduction de la taille d'image ET du dataset requis selon le modèle
    if "512px" in selected_model_name:
        img_size = (512, 512)
        current_dataset_path = DATASET_ELITE # La V6 Bis utilise le nouveau dataset
    elif "224px" in selected_model_name:
        img_size = (224, 224)
        current_dataset_path = DATASET_GEANT
    else:
        img_size = (180, 180)
        current_dataset_path = DATASET_GEANT
        
    st.info(f"Taille d'image requise : {img_size[0]}x{img_size[1]} pixels.")
    st.info(f"Dataset actif : {'Élite' if current_dataset_path == DATASET_ELITE else 'Géant'}")

# Récupération de la liste des noms (se met à jour selon le modèle choisi !)
class_names = get_pokemon_classes(current_dataset_path)

if not class_names:
    st.error(f"❌ Impossible de trouver le dataset dans : {current_dataset_path}. Vérifiez le chemin !")
    st.stop()

# --- ZONE PRINCIPALE : UPLOAD ---
uploaded_file = st.file_uploader("Glissez une image ici (JPG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Affichage de l'image uploadée
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Image à analyser", width=300)

    # Bouton de soumission
    if st.button("Lancer le Scan Pokédex 🔍", use_container_width=True):
        
        model_path = MODEL_PATHS[selected_model_name]
        if not os.path.exists(model_path):
            st.error(f"❌ Le fichier modèle est introuvable : {model_path}")
        else:
            with st.spinner("🧠 Connexion au réseau de neurones en cours..."):
                model = load_selected_model(model_path)
                
                # 2. Préparation de l'image
                img_resized = image.resize(img_size)
                img_array = tf.keras.preprocessing.image.img_to_array(img_resized)

                img_array = tf.expand_dims(img_array, 0) # Format Batch

                # 3. Prédiction
                predictions = model.predict(img_array)
                scores = tf.nn.softmax(predictions[0]) # Convertir en %
                
                # 4. Récupérer le Top 3
                top_3_indices = np.argsort(scores)[-3:][::-1]
                
            st.success("✅ Analyse terminée !")
            st.divider()
            
            st.subheader("🏆 Résultats du Scan (Top 3)")
            
            # 5. Affichage dans 3 belles colonnes
            cols = st.columns(3)
            
            for i, col in enumerate(cols):
                idx = top_3_indices[i]
                pokemon_name = class_names[idx]
                confidence = scores[idx] * 100
                
                with col:
                    if i == 0:
                        st.markdown(f"### 🥇 {pokemon_name}")
                    elif i == 1:
                        st.markdown(f"### 🥈 {pokemon_name}")
                    else:
                        st.markdown(f"### 🥉 {pokemon_name}")
                        
                    st.progress(int(confidence) / 100)
                    st.write(f"**Certitude : {confidence:.1f}%**")
                    
                    # Affichage de l'image d'exemple (utilise le bon dataset !)
                    example_img_path = get_example_image(current_dataset_path, pokemon_name)
                    if example_img_path:
                        ex_img = Image.open(example_img_path)
                        st.image(ex_img, caption=f"Exemple de {pokemon_name}", use_container_width=True)
                    else:
                        st.warning("Aucune image d'exemple trouvée.")