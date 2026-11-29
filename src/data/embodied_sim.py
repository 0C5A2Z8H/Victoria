"""Deterministic household skill execution. Spatial containment is represented by 'at'."""

from copy import deepcopy


def execute(scene, plan):
    state = deepcopy(scene)
    objects = state["objects"]
    state.setdefault("held", None)

    def station(name):
        if name == state["held"]:
            return state["location"]
        while "at" in objects[name]:
            name = objects[name]["at"]
            if objects[name].get("container") and not objects[name].get("open"):
                raise ValueError(f"{name} is closed")
            if name == state["held"]:
                return state["location"]
        return name

    for number, step in enumerate(plan, 1):
        action, target = step["action"], step["target"]
        if step["step"] != number or target not in objects:
            raise ValueError("Invalid step or unknown target")
        obj = objects[target]
        here = station(target)
        held = state["held"]
        if action == "navigate_to":
            state["location"] = here
            continue
        if here != state["location"]:
            raise ValueError(f"{target} is out of reach")
        if action == "pick_up" and held is None and obj.get("portable"):
            state["held"] = target
            obj.pop("at", None)
        elif action == "place_on" and held == target:
            dest = step["receptacle"]
            surface = objects[dest]
            if (
                dest == target
                or station(dest) != here
                or not (
                    surface.get("surface")
                    or surface.get("container")
                    and surface.get("open")
                )
            ):
                raise ValueError("Invalid receptacle")
            ancestor = dest
            while "at" in objects[ancestor]:
                ancestor = objects[ancestor]["at"]
                if ancestor == target:
                    raise ValueError("Cannot place an object inside itself")
            obj["at"] = dest
            state["held"] = None
        elif action in {"open", "close"} and obj.get("container"):
            obj["open"] = action == "open"
        elif action in {"toggle_on", "toggle_off"} and obj.get("switchable"):
            obj["on"] = action == "toggle_on"
        elif action == "clean" and (objects[here].get("sink") or here == "sink"):
            obj["clean"] = True
        elif (
            action == "slice"
            and obj.get("sliceable")
            and held
            and objects[held].get("tool") == "knife"
        ):
            obj["sliced"] = True
        elif action == "hand_over" and held == target:
            recipient = step.get("receptacle")
            if recipient is None:
                recipient = next(
                    (
                        name
                        for name, item in objects.items()
                        if item.get("person") and station(name) == here
                    ),
                    None,
                )
            if (
                recipient not in objects
                or not objects[recipient].get("person")
                or station(recipient) != here
            ):
                raise ValueError("A recipient must be present")
            obj["at"] = recipient
            state["held"] = None
        elif action == "inspect":
            obj["inspected"] = True
        else:
            raise ValueError(f"Cannot {action} {target}")
    return state
