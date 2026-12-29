// GENERATED from sw2robot/exporter/joint_types.py -- do not edit by hand.
// Regenerate: python -m sw2robot.exporter.joint_types > sw2robot/editor/web/joint-types.js
// What each joint type is; ask these instead of writing a list of types.
const FACTS = {
  "fixed": {
    "dof": 0,
    "has_range": false,
    "takes_axis": false,
    "turns": false,
    "editor_only": false
  },
  "revolute": {
    "dof": 1,
    "has_range": true,
    "takes_axis": true,
    "turns": true,
    "editor_only": false
  },
  "continuous": {
    "dof": 1,
    "has_range": false,
    "takes_axis": true,
    "turns": true,
    "editor_only": false
  },
  "prismatic": {
    "dof": 1,
    "has_range": true,
    "takes_axis": true,
    "turns": false,
    "editor_only": false
  },
  "planar": {
    "dof": 3,
    "has_range": false,
    "takes_axis": true,
    "turns": true,
    "editor_only": false
  },
  "floating": {
    "dof": 6,
    "has_range": false,
    "takes_axis": false,
    "turns": false,
    "editor_only": false
  },
  "mass_only": {
    "dof": 0,
    "has_range": false,
    "takes_axis": false,
    "turns": false,
    "editor_only": true
  }
};
// URDF: <axis> defaults to (1,0,0); a joint without one turns about x.
export const URDF_DEFAULT_AXIS = [1.0, 0.0, 0.0];

const fact = (t, name) => (Object.hasOwn(FACTS, t) ? FACTS[t][name] : false);
export const EDITOR_JOINT_TYPES = Object.keys(FACTS);
export const URDF_JOINT_TYPES = EDITOR_JOINT_TYPES.filter(t => !FACTS[t].editor_only);
export const isUrdfType = t => URDF_JOINT_TYPES.includes(t);
export const isEditorType = t => EDITOR_JOINT_TYPES.includes(t);
export const isEditorOnly = t => fact(t, 'editor_only');
export const dof = t => (isUrdfType(t) ? FACTS[t].dof : null);
export const isMovable = t => (dof(t) ?? 0) > 0;
export const isSingleDof = t => dof(t) === 1;
export const isMultiDof = t => (dof(t) ?? 0) > 1;
export const atMostOneDof = t => dof(t) === 0 || dof(t) === 1;
export const hasRange = t => fact(t, 'has_range');
export const takesAxis = t => fact(t, 'takes_axis');
export const turns = t => fact(t, 'turns');
export const isRotary = t => turns(t) && isSingleDof(t);
export const canMimic = t => isSingleDof(t);
