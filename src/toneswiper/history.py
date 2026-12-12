"""
Undo/redo history of the annotations of one audio file, as a list of states (snapshots), with the current position.
A state is any comparable value; recording a state equal to the current one does nothing.
"""


class History:

    MAX_STATES = 500

    def __init__(self, state):
        self.states = [state]
        self.index = 0  # of the current state

    @property
    def current(self):
        return self.states[self.index]

    def record(self, state) -> bool:
        """
        Adds a new state after the current one (dropping any states that could have been redone).
        Returns whether it was new.
        """
        if state == self.current:
            return False
        del self.states[self.index + 1:]
        self.states.append(state)
        if len(self.states) > self.MAX_STATES:
            del self.states[0]
        self.index = len(self.states) - 1
        return True

    def undo(self):
        """
        The previous state (which becomes the current one), or None if there is none.
        """
        if self.index == 0:
            return None
        self.index -= 1
        return self.current

    def redo(self):
        """
        The next state (which becomes the current one), or None if there is none.
        """
        if self.index == len(self.states) - 1:
            return None
        self.index += 1
        return self.current
