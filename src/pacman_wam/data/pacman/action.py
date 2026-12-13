from enum import IntEnum


class PacmanAction(IntEnum):
    STOP = 0
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4

    @classmethod
    def from_berkeley(cls, action: str) -> "PacmanAction":
        return cls[action.upper()]

    def to_berkeley(self) -> str:
        return self.name.capitalize()
