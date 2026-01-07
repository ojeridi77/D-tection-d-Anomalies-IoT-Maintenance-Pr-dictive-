import numpy as np

# Configuration par défaut
DEFAULT_TIME_STEPS = 10
DEFAULT_NOISE_LEVEL = 0.1


def generate_normal_data(batch_size: int, time_steps: int = DEFAULT_TIME_STEPS, seed: int = 42) -> np.ndarray:
    """
    Génère des données de capteurs simulées "Saines" (Sinusoïdales).

    Args:
        batch_size: Nombre d'échantillons à générer.
        time_steps: La durée de la fenêtre temporelle.
        seed: Graine aléatoire pour la reproductibilité.

    Returns:
        Un tableau Numpy de forme (batch_size, time_steps, 1)
    """
    if seed:
        np.random.seed(seed)

    # Axe temporel (de 0 à 2*Pi)
    t = np.linspace(0, 2 * np.pi, time_steps)

    # Signal de base (Machine qui tourne rond)
    base_signal = np.sin(t)

    # Ajout du bruit (Vibrations naturelles)
    # On répète le signal pour chaque élément du batch
    signals = np.tile(base_signal, (batch_size, 1))
    noise = np.random.normal(0, DEFAULT_NOISE_LEVEL, size=(batch_size, time_steps))

    final_signal = signals + noise

    # Reshape pour être compatible LSTM (Batch, Time, Features)
    return np.expand_dims(final_signal, axis=-1)


def generate_anomalous_data(batch_size: int, time_steps: int = DEFAULT_TIME_STEPS, seed: int = 99) -> np.ndarray:
    """
    Génère des données avec des défauts (pics anormaux).
    Utilisé pour tester si le modèle détecte bien les pannes.
    """
    # On part d'une base saine
    data = generate_normal_data(batch_size, time_steps, seed)

    # On injecte une anomalie (un pic soudain) au milieu de la séquence
    # L'anomalie est placée aléatoirement entre l'index 2 et 8
    mid_point = time_steps // 2
    data[:, mid_point:mid_point + 2, 0] += 3.0  # +3.0 crée un pic énorme

    return data


# --- Bloc de test unitaire ---
# Ce code ne s'exécute que si on lance ce fichier directement
if __name__ == "__main__":
    print("Test du module data_loader...")

    # Test génération normale
    normal_batch = generate_normal_data(batch_size=5)
    print(f"Forme des données normales : {normal_batch.shape}")
    print(f"Exemple de valeur : {normal_batch[0, 0, 0]:.4f}")

    # Test génération anomalie
    anomaly_batch = generate_anomalous_data(batch_size=5)
    print(f"Forme des données anormale : {anomaly_batch.shape}")
    print("Test terminé avec succès.")