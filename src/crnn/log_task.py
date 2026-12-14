class Task:
    def __init__(self, text: str):
        self.text = text
        self.finished = False
        self.started = False

    def start(self):
        if(not self.started):
            print(f"{self.text}...", end="", flush=True)
        self.started = True

    def done(self):
        if(not self.finished and self.started):
            print(" done")
        self.finished = True

    def x(self):
        self.done()
        self.start()

    def __enter__(self):
        self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.done()