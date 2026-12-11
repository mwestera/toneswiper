def main():
    from .app import main  # imported lazily, so that non-GUI modules (io, todi, ...) can be used without Qt
    return main()
