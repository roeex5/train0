"""
Event parser for homemade recording format.

Parses JSON event files and extracts structured action data with normalized coordinates.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import re

from ..utils.coordinate_utils import normalize_coordinates, get_primary_display_bounds


@dataclass
class Action:
    """Structured representation of a user action."""
    action_type: str  # MOUSE_CLICK, KEYBOARD_TYPE, KEYBOARD_SHORTCUT, etc.
    timestamp: int  # Milliseconds from session start

    # Mouse action parameters (None for keyboard actions)
    x_norm: Optional[float] = None
    y_norm: Optional[float] = None
    button: Optional[str] = None  # "left", "right", "middle"

    # Keyboard action parameters (None for mouse actions)
    text: Optional[str] = None  # For KEYBOARD_TYPE
    shortcut: Optional[str] = None  # For KEYBOARD_SHORTCUT
    keys: Optional[List[Dict[str, Any]]] = None  # Raw keys data

    # Context
    window_context: Optional[Dict[str, Any]] = None
    display_bounds: Optional[Dict[str, float]] = None
    screenshot_path: Optional[str] = None

    # Original data for debugging
    raw_event: Optional[Dict] = None


@dataclass
class ParsedEvent:
    """Complete parsed event with all metadata."""
    session_id: str
    machine_id: str
    session_start_time: str
    action: Action
    screenshot_path: str
    original_screenshot_path: str  # Path in original JSON
    system_info: Dict[str, str]


class EventParser:
    """Parser for event JSON files from the recording tool."""

    def __init__(self, data_dir: str):
        """
        Initialize parser.

        Args:
            data_dir: Path to directory containing event JSON and JPG files
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")

    def parse_event_file(self, json_path: Path) -> Optional[ParsedEvent]:
        """
        Parse a single event JSON file.

        Args:
            json_path: Path to JSON file

        Returns:
            ParsedEvent or None if parsing fails
        """
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)

            # Extract session metadata
            session_id = data.get('session_id')
            machine_id = data.get('machine_id')
            session_start_time = data.get('session_start_time')
            timestamp = data.get('timestamp')
            event_type = data.get('event_type')

            # Parse the event
            event = data.get('event', {})

            # Build Action object
            action = self._parse_action(event, event_type, timestamp)

            # Find corresponding screenshot
            screenshot_filename = json_path.stem + '.jpg'
            screenshot_path = json_path.parent / screenshot_filename

            if not screenshot_path.exists():
                print(f"Warning: Screenshot not found for {json_path.name}")
                return None

            action.screenshot_path = str(screenshot_path)

            # Build ParsedEvent
            parsed_event = ParsedEvent(
                session_id=session_id,
                machine_id=machine_id,
                session_start_time=session_start_time,
                action=action,
                screenshot_path=str(screenshot_path),
                original_screenshot_path=data.get('screenshot_path', ''),
                system_info=data.get('system', {})
            )

            return parsed_event

        except Exception as e:
            print(f"Error parsing {json_path}: {e}")
            return None

    def _parse_action(
        self,
        event: Dict,
        event_type: str,
        timestamp: int
    ) -> Action:
        """
        Parse action from event data.

        Args:
            event: Event dictionary from JSON
            event_type: "mouse" or "keyboard"
            timestamp: Timestamp in milliseconds

        Returns:
            Action object
        """
        # Extract common fields
        window_context = event.get('window_context')
        display = event.get('display', {})
        display_bounds = get_primary_display_bounds(display)

        if event_type == 'mouse':
            return self._parse_mouse_action(
                event, timestamp, window_context, display_bounds
            )
        elif event_type == 'keyboard':
            return self._parse_keyboard_action(
                event, timestamp, window_context, display_bounds
            )
        else:
            raise ValueError(f"Unknown event type: {event_type}")

    def _parse_mouse_action(
        self,
        event: Dict,
        timestamp: int,
        window_context: Optional[Dict],
        display_bounds: Dict[str, float]
    ) -> Action:
        """Parse mouse click action."""
        x = event.get('x')
        y = event.get('y')
        button_raw = event.get('button', 'Button.left')

        # Normalize coordinates
        x_norm, y_norm = normalize_coordinates(x, y, display_bounds)

        # Clean button string (e.g., "Button.left" -> "left")
        button = button_raw.replace('Button.', '') if button_raw else 'left'

        # Determine if it's a double-click (we'll handle this later with temporal analysis)
        # For now, all mouse events are MOUSE_CLICK
        action_type = 'MOUSE_CLICK'

        return Action(
            action_type=action_type,
            timestamp=timestamp,
            x_norm=x_norm,
            y_norm=y_norm,
            button=button,
            window_context=window_context,
            display_bounds=display_bounds,
            raw_event=event
        )

    def _parse_keyboard_action(
        self,
        event: Dict,
        timestamp: int,
        window_context: Optional[Dict],
        display_bounds: Dict[str, float]
    ) -> Action:
        """Parse keyboard action (typing or shortcut)."""
        key = event.get('key', '')
        keys = event.get('keys', [])
        is_merged = event.get('is_merged', False)

        # Determine if it's a shortcut or typing
        action_type, text, shortcut = self._classify_keyboard_action(key, keys)

        return Action(
            action_type=action_type,
            timestamp=timestamp,
            text=text,
            shortcut=shortcut,
            keys=keys,
            window_context=window_context,
            display_bounds=display_bounds,
            raw_event=event
        )

    def _classify_keyboard_action(
        self,
        key: str,
        keys: List[Dict]
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Classify keyboard action as typing or shortcut.

        Args:
            key: Concatenated key string (e.g., "hello" or "Cmd-Key.tab")
            keys: List of individual key events

        Returns:
            Tuple of (action_type, text, shortcut)
        """
        # Shortcut indicators
        shortcut_patterns = [
            'Cmd-', 'Ctrl-', 'Alt-', 'Shift-',
            'Key.tab', 'Key.enter', 'Key.esc', 'Key.backspace',
            'Key.delete', 'Key.caps_lock', 'Key.up', 'Key.down',
            'Key.left', 'Key.right', 'Key.home', 'Key.end',
            'Key.page_up', 'Key.page_down'
        ]

        # Check if any shortcut pattern is in the key string
        is_shortcut = any(pattern in key for pattern in shortcut_patterns)

        if is_shortcut:
            # It's a keyboard shortcut
            # Extract the shortcut (use first key if multiple)
            if keys and len(keys) > 0:
                shortcut = keys[0].get('key', key)
            else:
                shortcut = key
            return 'KEYBOARD_SHORTCUT', None, shortcut
        else:
            # It's typing
            # Reconstruct text from keys
            if keys:
                text = ''.join([k.get('key', '') for k in keys])
            else:
                text = key
            return 'KEYBOARD_TYPE', text, None

    def parse_all_events(self) -> List[ParsedEvent]:
        """
        Parse all events in the data directory.

        Returns:
            List of ParsedEvent objects, sorted by timestamp
        """
        json_files = sorted(self.data_dir.glob('event_*.json'))

        print(f"Found {len(json_files)} JSON files in {self.data_dir}")

        parsed_events = []
        for json_path in json_files:
            parsed_event = self.parse_event_file(json_path)
            if parsed_event:
                parsed_events.append(parsed_event)

        # Sort by timestamp
        parsed_events.sort(key=lambda e: e.action.timestamp)

        print(f"Successfully parsed {len(parsed_events)} events")

        return parsed_events

    def get_event_statistics(self, events: List[ParsedEvent]) -> Dict:
        """
        Get statistics about parsed events.

        Args:
            events: List of parsed events

        Returns:
            Dictionary with statistics
        """
        if not events:
            return {}

        action_types = {}
        button_counts = {}
        total_duration = 0

        for event in events:
            action = event.action

            # Count action types
            action_types[action.action_type] = action_types.get(action.action_type, 0) + 1

            # Count mouse buttons
            if action.button:
                button_counts[action.button] = button_counts.get(action.button, 0) + 1

            # Track duration
            if action.timestamp > total_duration:
                total_duration = action.timestamp

        return {
            'total_events': len(events),
            'action_types': action_types,
            'button_counts': button_counts,
            'total_duration_ms': total_duration,
            'total_duration_hours': total_duration / (1000 * 60 * 60),
            'avg_event_spacing_ms': total_duration / len(events) if events else 0,
            'session_id': events[0].session_id if events else None,
            'machine_id': events[0].machine_id if events else None,
        }

    def filter_events_by_type(
        self,
        events: List[ParsedEvent],
        action_type: str
    ) -> List[ParsedEvent]:
        """
        Filter events by action type.

        Args:
            events: List of parsed events
            action_type: Action type to filter for

        Returns:
            Filtered list of events
        """
        return [e for e in events if e.action.action_type == action_type]


def validate_coordinates(events: List[ParsedEvent]) -> Dict[str, List]:
    """
    Validate that all normalized coordinates are in [0, 1] range.

    Args:
        events: List of parsed events

    Returns:
        Dictionary with validation results
    """
    issues = {
        'out_of_range': [],
        'negative_coords': [],
        'missing_coords': []
    }

    for event in events:
        action = event.action

        if action.action_type == 'MOUSE_CLICK':
            if action.x_norm is None or action.y_norm is None:
                issues['missing_coords'].append({
                    'timestamp': action.timestamp,
                    'screenshot': event.screenshot_path
                })
            elif not (0 <= action.x_norm <= 1 and 0 <= action.y_norm <= 1):
                issues['out_of_range'].append({
                    'timestamp': action.timestamp,
                    'x_norm': action.x_norm,
                    'y_norm': action.y_norm,
                    'screenshot': event.screenshot_path
                })

    return issues
