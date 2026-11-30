"""Funzioni eseguite nei processi di lavoro durante i test (devono stare in un modulo importabile: contesto «spawn»)."""
import os
import time


def sleep_then(arg):
    secs, value = arg
    time.sleep(secs)
    return value


def pid_then_hang(path):
    """Scrive il proprio pid e poi resta bloccato (simula homr appeso)."""
    with open(path, "w") as f:
        f.write(str(os.getpid()))
    time.sleep(3600)
