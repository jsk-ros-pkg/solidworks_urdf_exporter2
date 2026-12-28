"""UI-independent state for a CAD-derived module under configuration.

The View (the web editor today, React/Three.js later) only *reads* this; the core API
mutates it; export consumes it.  Pydantic so it serializes to JSON for a
REST/WebSocket payload without change.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import (
    BaseModel,
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from sw2robot.exporter.joint_types import is_single_dof

# the JointEdit fields of <dynamics>/<safety_controller>/<calibration>
PHYSICS_FIELDS = (
    "damping", "friction",
    "soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity",
    "cal_rising", "cal_falling",
)


class _Edit(BaseModel):
    # The fields whose value the base URDF has is taken away (``<mimic>``
    # dropped, a ``<limit>`` effort back to the writer's default).  A None
    # alone means "no edit": the base URDF's value stays.  Only the fields
    # of :attr:`CLEARABLE` can be here; a sidecar written before this
    # existed has none, so its Nones read as before.  Set a value and the
    # field leaves this list (:meth:`__setattr__`).
    cleared: list[str] = Field(default_factory=list)

    CLEARABLE: ClassVar[tuple[str, ...]] = ()

    def __setattr__(self, name, value):
        if value is not None and name in self.cleared:
            super().__setattr__(
                "cleared", [f for f in self.cleared if f != name])
        super().__setattr__(name, value)

    @model_serializer(mode="wrap")
    def _without_no_clear(self, handler):
        # nothing taken away is written as before ``cleared`` existed
        out = handler(self)
        if isinstance(out, dict) and not out.get("cleared", True):
            out.pop("cleared")
        return out

    @field_validator("cleared")
    @classmethod
    def _clearable(cls, value):
        bad = [f for f in value if f not in cls.CLEARABLE]
        if bad:
            raise ValueError(f"cannot be taken away: {bad}")
        return sorted(set(value))

    def take_away(self, name: str) -> None:
        """Take away what the base URDF has for ``name``: the one way an
        edit says "none" where a None would say "no edit"."""
        if name not in self.CLEARABLE:
            raise ValueError(f"{name!r} cannot be taken away")
        super().__setattr__(name, None)
        if name not in self.cleared:
            super().__setattr__("cleared", sorted({*self.cleared, name}))

    def taken_away(self, name: str) -> bool:
        """Whether ``name`` is taken away (see :meth:`take_away`)."""
        return name in self.cleared and getattr(self, name) is None

    def is_empty(self) -> bool:
        """Nothing set: every field at its default.  Such an entry means the
        same as no entry at all."""
        return not self.model_dump(exclude_defaults=True)


class JointEdit(_Edit):
    """Interactive overlay edits for ONE joint -- the operations robot-compiler's
    GUI exposes (rename / limits / mimic / servo mapping).  All fields optional;
    only the set ones are applied on top of the CAD-derived URDF.

    Axis flip / joint-type change are intentionally NOT here: robot-compiler
    treats axis and type as fixed properties of the module URDF, so those are
    sw2robot.exporter's job (joint-config YAML), not an export-time overlay.
    """

    rename: str | None = None
    lower: float | None = None
    upper: float | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0
    servo_id: int | None = None
    direction: int = 1            # +1 normal, -1 reversed
    angle_offset: float = 0.0
    # Actuator limits (None = keep the CAD URDF default); effort N*m, velocity rad/s
    effort: float | None = None
    velocity: float | None = None
    # Optional URDF joint physics (None per field = element/attr omitted):
    #   <dynamics damping= friction=>
    damping: float | None = None
    friction: float | None = None
    #   <safety_controller soft_lower_limit= soft_upper_limit= k_position= k_velocity=>
    soft_lower_limit: float | None = None
    soft_upper_limit: float | None = None
    k_position: float | None = None
    k_velocity: float | None = None
    #   <calibration rising= falling=>
    cal_rising: float | None = None
    cal_falling: float | None = None
    servo_model: str | None = None   # e.g. "HLS3606M" (drives profile auto-fill)
    # CAD-specific edits robot-compiler can't do (axis/type live in the URDF):
    flip_axis: bool = False       # negate the joint's <axis xyz>
    jtype: str | None = None   # override joint type (revolute/continuous/...)
    # the overlay holds this joint's physics (PHYSICS_FIELDS, taken over from
    # the base URDF by core.set_joint_physics): a None there drops the
    # attribute.  Without it the base URDF's physics stay as they are, so an
    # edit of something else (a rename, a range) never touches them.
    physics: bool = False

    CLEARABLE: ClassVar[tuple[str, ...]] = ("mimic_joint", "effort", "velocity")

    @model_validator(mode="before")
    @classmethod
    def _legacy_physics(cls, data):
        # a sidecar written before ``physics`` existed holds the joint's
        # physics whenever it sets one of them
        if (isinstance(data, dict) and "physics" not in data
                and any(data.get(k) is not None for k in PHYSICS_FIELDS)):
            data = {**data, "physics": True}
        return data


class LinkEdit(_Edit):
    """Interactive overlay edits for ONE link -- the per-link properties the
    joint overlay can't carry: visual colour and the inertial mass / centre of
    mass / inertia tensor.  All fields optional; only the set ones are applied on
    top of the base URDF.  Keyed by the link's name in the base URDF."""

    # the name the link is served and exported as; left out of a dump when
    # unset, so the sidecar of a link that is not renamed stays as it was
    rename: str | None = Field(default=None, exclude_if=lambda v: v is None)
    color: str | None = None       # "#RRGGBB" (None = keep the URDF default)
    mass: float | None = None      # kg (None = keep)
    com: list[float] | None = None     # inertial origin xyz [x, y, z] (None = keep)
    # inertia tensor [ixx, ixy, ixz, iyy, iyz, izz] (None = keep)
    inertia: list[float] | None = None
    # mass-only: drop this link's visual/collision but keep its inertial, then
    # fold it into its fixed parent on build -- weight kept, geometry gone
    mass_only: bool = False


class RobotCompilerState(BaseModel):
    """Everything needed to configure + export one CAD module, GUI-free.

    ``joints``/``links``/``root_link`` are the parsed *base* URDF (as built by
    sw2robot.exporter).  ``edits`` is the interactive overlay, keyed by the joint's
    ORIGINAL name (so a rename never loses its anchor)."""

    robot_name: str
    urdf_path: str
    package_dir: str
    joints: list[dict] = Field(default_factory=list)
    links: list[dict] = Field(default_factory=list)
    root_link: str | None = None
    edits: dict[str, JointEdit] = Field(default_factory=dict)
    # per-link overlay (colour / inertial), keyed by the link's ORIGINAL name
    link_edits: dict[str, LinkEdit] = Field(default_factory=dict)

    @field_serializer("edits", "link_edits")
    def _sorted_overlay(self, value: dict, _info):
        """The overlays are keyed by name, so their order means nothing; write
        them sorted so a dump (the .sw2robot.json sidecar, ``--state-out``,
        the URDF-mode undo snapshot) depends only on the edits it holds, not
        on the order an edit, undo or redo inserted them.  An entry with
        nothing set is left out, as it means the same as no entry
        (:meth:`_Edit.is_empty`).  ``joints``/``links`` keep the URDF's
        order."""
        return {k: value[k] for k in sorted(value) if not value[k].is_empty()}

    def edit_for(self, joint_name: str) -> JointEdit:
        """Get (creating if needed) the overlay for ``joint_name``."""
        return self.edits.setdefault(joint_name, JointEdit())

    def link_edit_for(self, link_name: str) -> LinkEdit:
        """Get (creating if needed) the per-link overlay for ``link_name``."""
        return self.link_edits.setdefault(link_name, LinkEdit())

    def effective_name(self, joint_name: str) -> str:
        e = self.edits.get(joint_name)
        return e.rename if (e and e.rename) else joint_name

    def effective_link_name(self, link_name: str) -> str:
        """The name the link ``link_name`` (its base-URDF name) is served
        and exported as."""
        e = self.link_edits.get(link_name)
        return e.rename if (e and e.rename) else link_name

    def served_joint_names(self) -> dict[str, str]:
        """``{served joint name: base-URDF name}`` -- the overlay is keyed
        by base-URDF names, the editor serves the effective ones."""
        return {self.effective_name(j["name"]): j["name"] for j in self.joints}

    def served_link_names(self) -> dict[str, str]:
        """``{served link name: base-URDF name}``, as
        :meth:`served_joint_names` for the links."""
        return {self.effective_link_name(ln["name"]): ln["name"]
                for ln in self.links}

    def renames(self) -> tuple[dict[str, str], dict[str, str]]:
        """``(joints, links)``: each ``{base-URDF name: new name}`` of the
        names the overlay changes -- what :func:`core.rename_in_urdf`
        applies."""
        return ({k: e.rename for k, e in self.edits.items()
                 if e.rename and e.rename != k},
                {k: e.rename for k, e in self.link_edits.items()
                 if e.rename and e.rename != k})

    def link_colors(self) -> dict[str, str]:
        """``{served link name: '#RRGGBB'}`` of the overlay's colours --
        what an export repaints the meshes of the URDF it is given with."""
        return {self.effective_link_name(k): e.color
                for k, e in self.link_edits.items() if e.color}

    def effective_type(self, joint: dict) -> str | None:
        """The joint's type with the overlay's ``jtype`` override applied -- so a
        joint made movable (or fixed) via :func:`core.set_joint_type` is treated
        consistently by mimic validation and ``movable_joints``."""
        e = self.edits.get(joint["name"])
        return e.jtype if (e and e.jtype) else joint.get("type")

    def movable_joints(self) -> list[dict]:
        return [j for j in self.joints
                if is_single_dof(self.effective_type(j))]
