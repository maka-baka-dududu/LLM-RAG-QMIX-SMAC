from enum import Enum


class TacticalCommand(Enum):
    FOCUS_FIRE = "FOCUS_FIRE"
    RETREAT = "RETREAT"
    HOLD_POSITION = "HOLD_POSITION"
    AGGRESSIVE = "AGGRESSIVE"
    DEFAULT = "DEFAULT"


VALID_COMMANDS = [command.value for command in TacticalCommand]


def command_to_index(command):
    if isinstance(command, TacticalCommand):
        value = command.value
    else:
        value = str(command)
    try:
        return VALID_COMMANDS.index(value)
    except ValueError:
        return VALID_COMMANDS.index(TacticalCommand.DEFAULT.value)
