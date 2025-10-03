import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Pokémon Captioning", page_icon="✨", layout="centered"
)

st.title(
    "🟡 Pokémon Image Captioning [Prédicteur non fonctionnel pour l'instant !!]"
)
st.markdown(
    "Dépose une image de Pokémon et je prédirai **son type** et une **description**."
)

# Uploader
uploaded_file = st.file_uploader(
    "Glisse-dépose ton image ici (ou clique pour sélectionner)",
    type=["png", "jpg", "jpeg"],
)

# Affichage image
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Image uploadée", use_container_width=True)

    st.subheader("🔮 Résultats")
    # Placeholders
    type_placeholder = st.empty()
    desc_placeholder = st.empty()

    # Pour l'instant on met des valeurs factices (mock)
    type_placeholder.markdown("**Type prédit :** ⚡ Électrik")
    desc_placeholder.markdown(
        "**Description :** Un Pokémon jaune avec des joues rouges qui accumule de l’électricité."
    )
else:
    st.info("💡 Charge une image pour voir les prédictions")
