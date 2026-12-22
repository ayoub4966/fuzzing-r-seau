
from boofuzz import (
    Session,
    Target,
    TCPSocketConnection,
    s_initialize,
    s_static,
    s_string,
    s_get,
)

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

    target = Target(
        connection=TCPSocketConnection(
            TARGET_IP,
            TARGET_PORT
        )
    )

    session = Session(
        target=target,
        sleep_time=0.2
    )

    request = define_protocol()

    session.connect(request)

    return session


# Lancement
if __name__ == "__main__":

    print("[*] Initialisation du moteur Boofuzz")
    print(f"[*] Serveur cible : {TARGET_IP}:{TARGET_PORT}")

    session = create_session()

    print("[*] Début de la campagne de fuzzing")

    session.fuzz()

    print("[+] Campagne terminée")
