
from boofuzz import (
    Session,
    Target,
    s_initialize,
    s_static,
    s_string,
    s_get,
)

if __package__:
    from .o3_detection import ObservedTCPSocketConnection, O3Detector
else:
    from o3_detection import ObservedTCPSocketConnection, O3Detector

# Configuration du serveur cible
TARGET_IP = "192.168.238.10"
TARGET_PORT = 9000


# Définition du protocole LOGIN
def define_protocol():

    s_initialize(name="LOGIN")

    s_static("LOGIN|", name="command")

    s_string(
        "ayoub",
        name="username",
        max_len=100
    )

    s_static("|", name="separator")

    s_string(
        "1234",
        name="password",
        max_len=100
    )

    # Terminateur de la requête
    s_static("\n", name="end")

    # Récupérer la requête réellement construite
    return s_get("LOGIN")


# Configuration de Boofuzz
def create_session():

    connection = ObservedTCPSocketConnection(
        TARGET_IP,
        TARGET_PORT,
        send_timeout=5.0,
        recv_timeout=5.0,
    )
    target = Target(
        connection=connection
    )

    session = Session(
        target=target,
        sleep_time=0.2,
        receive_data_after_each_request=True,
        receive_data_after_fuzz=True,
    )

    request = define_protocol()

    session.connect(request)
    detector = O3Detector(connection, TARGET_IP, TARGET_PORT)
    session.register_post_test_case_callback(detector.detect_defect)

    return session


# Lancement
if __name__ == "__main__":

    print("[*] Initialisation du moteur Boofuzz")
    print(f"[*] Serveur cible : {TARGET_IP}:{TARGET_PORT}")

    session = create_session()

    print("[*] Début de la campagne de fuzzing")

    session.fuzz()

    print("[+] Campagne terminée")
