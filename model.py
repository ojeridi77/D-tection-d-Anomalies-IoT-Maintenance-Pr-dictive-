import tensorflow as tf
from tensorflow import keras


def build_lstm_autoencoder(time_steps: int, features: int = 1, learning_rate: float = 0.001) -> keras.Model:
    """
    Construit et compile l'architecture du LSTM Autoencoder.

    Architecture :
    1. Encoder : Comprime la séquence temporelle en un vecteur latent (résumé).
    2. Decoder : Reconstruit la séquence temporelle à partir du résumé.

    Args:
        time_steps: Longueur de la séquence (ex: 10 secondes).
        features: Nombre de capteurs (ex: 1).
        learning_rate: Vitesse d'apprentissage de l'optimiseur.

    Returns:
        Un modèle Keras compilé prêt à l'entraînement.
    """

    # --- 1. Encoder (Compression) ---
    # Input : Séquence brute
    inputs = keras.Input(shape=(time_steps, features))

    # LSTM couche 1 : Garde la structure temporelle (return_sequences=True)
    x = keras.layers.LSTM(16, activation='relu', return_sequences=True)(inputs)

    # LSTM couche 2 (Bottleneck) : Résume tout en un vecteur (return_sequences=False)
    # C'est ici que le modèle est forcé de "comprendre" la logique
    encoded = keras.layers.LSTM(4, activation='relu', return_sequences=False)(x)

    # --- 2. Decoder (Reconstruction) ---
    # Pont : On répète le vecteur résumé pour recréer une séquence temporelle
    x = keras.layers.RepeatVector(time_steps)(encoded)

    # LSTM couche 3 : On regonfle l'information
    x = keras.layers.LSTM(16, activation='relu', return_sequences=True)(x)

    # Sortie : On projette chaque pas de temps vers 1 valeur (le signal reconstruit)
    decoded = keras.layers.TimeDistributed(keras.layers.Dense(features))(x)

    # --- 3. Compilation ---
    model = keras.Model(inputs=inputs, outputs=decoded, name="LSTM_Autoencoder")

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    # On utilise MSE (Mean Squared Error) car on veut minimiser l'écart entre entrée et sortie
    model.compile(optimizer=optimizer, loss='mse')

    return model


# --- Bloc de test unitaire ---
if __name__ == "__main__":
    print("Test du module model...")

    # On essaie de construire le modèle pour voir s'il n'y a pas d'erreur de dimension
    try:
        test_model = build_lstm_autoencoder(time_steps=10, features=1)
        test_model.summary()
        print("\n Modèle construit avec succès.")
    except Exception as e:
        print(f"\n Erreur lors de la construction : {e}")