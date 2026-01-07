import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Import de TES modules (l'architecture modulaire en action)
import data_loader
import model as model_factory

# --- Configuration du Pipeline ---
TIME_STEPS = 10
BATCH_SIZE = 32
EPOCHS = 20
TRAIN_SAMPLES = 1000  # Nombre de données pour apprendre le "normal"


def train_and_calibrate():
    """
    1. Charge les données.
    2. Entraîne le modèle.
    3. Calcule le seuil de détection (Threshold).
    """
    print("--- 1. Chargement des données d'entraînement (Saines) ---")
    X_train = data_loader.generate_normal_data(TRAIN_SAMPLES, TIME_STEPS)

    print("--- 2. Construction et Entraînement du modèle ---")
    autoencoder = model_factory.build_lstm_autoencoder(TIME_STEPS)

    # On entraîne le modèle à reconstruire l'entrée (X_train -> X_train)
    history = autoencoder.fit(
        X_train, X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1
    )

    print("--- 3. Calibration du Seuil (Threshold) ---")
    # On regarde comment le modèle se débrouille sur les données qu'il connait
    reconstructions = autoencoder.predict(X_train)
    train_loss = tf.keras.losses.mae(reconstructions, X_train)

    # Règle des 3 Sigma : Moyenne + 3 * Ecart-type
    # Cela couvre 99.7% des cas normaux. Tout ce qui dépasse est une anomalie.
    threshold = np.mean(train_loss) + 3 * np.std(train_loss)
    print(f"✅ Seuil calibré à : {threshold:.4f}")

    return autoencoder, threshold


def test_detection(model, threshold):
    """
    Simule une anomalie et vérifie si le système la détecte.
    """
    print("\n--- 4. Test de Détection en situation réelle ---")

    # On génère un cas piège (avec un pic anormal)
    X_test_anomaly = data_loader.generate_anomalous_data(1, TIME_STEPS)

    # Le modèle essaie de le reconstruire
    reconstruction = model.predict(X_test_anomaly)
    loss = np.mean(np.abs(reconstruction - X_test_anomaly))

    print(f"Erreur de reconstruction : {loss:.4f}")
    print(f"Seuil autorisé : {threshold:.4f}")

    if loss > threshold:
        print(" ALERTE : Anomalie détectée ! (Succès)")
    else:
        print(" Échec : L'anomalie est passée inaperçue.")

    # Visualisation pour le rapport
    plot_results(X_test_anomaly[0], reconstruction[0], threshold, loss)


def plot_results(original, reconstructed, threshold, loss):
    plt.figure(figsize=(10, 5))
    plt.plot(original, 'b', label='Signal Entrant (Capteur)')
    plt.plot(reconstructed, 'r', label='Reconstruction (IA)')
    plt.fill_between(np.arange(len(original)), original[:, 0], reconstructed[:, 0], color='lightcoral', alpha=0.5,
                     label='Erreur')
    plt.title(f"Détection d'Anomalie\nErreur: {loss:.4f} > Seuil: {threshold:.4f}")
    plt.legend()
    plt.show()


# --- Point d'entrée du script ---
if __name__ == "__main__":
    # Lance tout le pipeline
    trained_model, threshold_value = train_and_calibrate()
    test_detection(trained_model, threshold_value)