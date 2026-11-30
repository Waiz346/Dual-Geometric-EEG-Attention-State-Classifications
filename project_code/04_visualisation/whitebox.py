import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import matplotlib.patches as patches

# ---------------------------------------------------------
# STEP 1: How to SAVE your model (Run this in your training script)
# ---------------------------------------------------------
def save_trained_model(model, filepath='hyperbolic_bci.pth'):
    """
    Call this at the very end of your training loop in myCode.py
    """
    torch.save(model.state_dict(), filepath)
    print(f"Model successfully saved to {filepath}")


# ---------------------------------------------------------
# STEP 2: How to LOAD and USE the model in a NEW session
# ---------------------------------------------------------
def load_trained_model(model_class, config, filepath='hyperbolic_bci.pth'):
    """
    Loads the trained weights into a fresh model instance.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 140 is the input dimension from your Hybrid Extraction (84 TS + 56 Amp)
    model = model_class(140, config).to(device)
    model.load_state_dict(torch.load(filepath, map_location=device))
    model.eval() # Set to evaluation mode (turns off dropout)
    return model

# ---------------------------------------------------------
# STEP 3: The "White-Box" Extraction
# ---------------------------------------------------------
def extract_poincare_embeddings(model, X_features):
    """
    Passes data through the network but stops halfway to extract 
    the actual Hyperbolic coordinates (the White-Box view).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_tensor = torch.FloatTensor(X_features).to(device)
    
    with torch.no_grad():
        # 1. Pass through the Euclidean bottleneck
        z = model.encoder(X_tensor)
        # 2. Map into the Poincaré Ball (This is the White-Box coordinate!)
        h_hyp = model.ball.expmap0(z)
        # 3. Get the learned Class Prototypes (the baskets)
        p_prototypes = model.ball.project(model.prototypes)
        
    return h_hyp.cpu().numpy(), p_prototypes.cpu().numpy()

# ---------------------------------------------------------
# STEP 4: The Live Clinical Dashboard (Plotting)
# ---------------------------------------------------------
def plot_clinical_dashboard(embeddings, labels, prototypes):
    """
    Reduces the 32-dimensional hyperbolic space to 2D for the screen,
    proving the network physically separates the cognitive tree.
    """
    # 1. Reduce to 2D for the screen
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    prototypes_2d = pca.transform(prototypes)
    
    # Scale down points to ensure they stay inside the disk visual boundary
    embeddings_norm = np.linalg.norm(embeddings_2d, axis=1, keepdims=True)
    embeddings_2d = embeddings_2d / (embeddings_norm + 1.2)
    
    proto_norm = np.linalg.norm(prototypes_2d, axis=1, keepdims=True)
    prototypes_2d = prototypes_2d / (proto_norm + 1.2)

    # 2. Setup the Plot
    fig, ax = plt.subplots(figsize=(9, 9))
    circle = plt.Circle((0, 0), 1, color='black', fill=False, linewidth=2, linestyle='--')
    ax.add_artist(circle)
    
    colors = ['#2ca02c', '#ff7f0e', '#d62728']
    class_names = ['Focused', 'Unfocused', 'Drowsy']
    
    # 3. Plot the brainwave embeddings
    for i in range(3):
        idx = (labels == i)
        ax.scatter(embeddings_2d[idx, 0], embeddings_2d[idx, 1], 
                   c=colors[i], label=f"{class_names[i]} Brainwaves", 
                   alpha=0.4, edgecolors='none', s=40)
        
    # 4. Plot the Prototypes (The "Baskets" the network learned)
    for i in range(3):
        ax.scatter(prototypes_2d[i, 0], prototypes_2d[i, 1], 
                   c=colors[i], marker='*', s=400, edgecolors='black', 
                   linewidth=2, label=f"{class_names[i]} Prototype")

    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_aspect('equal')
    ax.set_title("White-Box Interpretability: Cognitive State Hyperbolic Mapping", fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    plt.show()

# --- Example of how to use this in a separate Python session ---
if __name__ == "__main__":
    print("Example: Loading saved model and generating White-Box Dashboard...")
    # 1. Load your trained model (Requires the HyperbolicEEGNet class to be defined or imported)
    # model = load_trained_model(HyperbolicEEGNet, CONFIG, 'hyperbolic_bci.pth')
    
    # 2. Pass in your test subject's features
    # embeddings, prototypes = extract_poincare_embeddings(model, X_test_scaled)
    
    # 3. Plot the dashboard
    # plot_clinical_dashboard(embeddings, y_test, prototypes)
    print("Functions are ready for deployment!")