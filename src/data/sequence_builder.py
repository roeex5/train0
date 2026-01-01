"""
Sequence builder for constructing action history context.

Builds input prompts with historical actions for the model.
"""

from typing import List, Optional, Dict
from dataclasses import dataclass
from .parser import ParsedEvent, Action


@dataclass
class SequenceSample:
    """
    A training sample with screenshot BEFORE action and action history.

    Key relationships:
    - screenshot_event is always the last event in history (events[i-1])
    - history does NOT include current_event (disjoint)
    - target_action is REDUNDANT (same as current_event.action), kept for convenience
    - Only 1 image is loaded: from screenshot_event.screenshot_path
    """
    current_event: ParsedEvent  # Event with the action to predict
    history: List[ParsedEvent]  # Previous N events (NOT including current_event)
    target_action: Action  # REDUNDANT: same as current_event.action, kept for convenience
    screenshot_event: ParsedEvent  # ALWAYS events[i-1], provides the screenshot BEFORE action


class SequenceBuilder:
    """Builds sequences with action history for training."""

    def __init__(self, history_length: int = 5):
        """
        Initialize sequence builder.

        Args:
            history_length: Number of previous actions to include in context
        """
        self.history_length = history_length

    def build_sequences(self, events: List[ParsedEvent]) -> List[SequenceSample]:
        """
        Build sequences from list of events.

        IMPORTANT: Uses screenshot from event i-1 to predict action at event i.
        This prevents the model from "cheating" by seeing the result of the action.

        Args:
            events: List of parsed events (should be sorted by timestamp)

        Returns:
            List of SequenceSample objects
        """
        samples = []

        # Start from index 1 since we need at least one previous event for the screenshot
        for i in range(1, len(events)):
            current_event = events[i]

            # Get history (previous N events, not including current)
            start_idx = max(0, i - self.history_length)
            history = events[start_idx:i]

            # Use screenshot from the PREVIOUS event (i-1)
            # This is the screen state BEFORE the action happened
            screenshot_event = events[i - 1]

            # Create sample
            sample = SequenceSample(
                current_event=current_event,
                history=history,
                target_action=current_event.action,
                screenshot_event=screenshot_event
            )
            samples.append(sample)

        return samples

    def build_prompt(
        self,
        sample: SequenceSample,
        include_window_context: bool = True,
        include_timestamps: bool = True
    ) -> str:
        """
        Build text prompt for the model.

        Args:
            sample: SequenceSample with current event and history
            include_window_context: Whether to include app/URL context
            include_timestamps: Whether to include time deltas

        Returns:
            Text prompt string
        """
        prompt_parts = [
            "You are a computer use agent. Based on the screenshot and recent actions, predict the next action."
        ]

        # Add window context if available and requested
        if include_window_context and sample.current_event.action.window_context:
            ctx = sample.current_event.action.window_context
            app_name = ctx.get('app_name', 'Unknown')
            url = ctx.get('url', '')
            title = ctx.get('title', '')

            context_str = f"\nCurrent application: {app_name}"
            if url:
                context_str += f"\nURL: {url}"
            elif title:
                context_str += f"\nWindow title: {title}"

            prompt_parts.append(context_str)

        # Add action history
        if sample.history:
            prompt_parts.append("\nRecent actions:")

            current_time = sample.current_event.action.timestamp

            for idx, event in enumerate(sample.history, 1):
                action = event.action

                # Calculate time delta
                time_delta_ms = current_time - action.timestamp
                time_delta_s = time_delta_ms / 1000

                # Format action
                action_str = self._format_action(action)

                if include_timestamps:
                    prompt_parts.append(f"{idx}. [{int(time_delta_s)}s ago] {action_str}")
                else:
                    prompt_parts.append(f"{idx}. {action_str}")
        else:
            prompt_parts.append("\nRecent actions: None (this is the first action)")

        # Add instruction
        prompt_parts.append("\nCurrent screenshot: [IMAGE]")
        prompt_parts.append("\nWhat action should be taken next? Respond in JSON format.")

        return "\n".join(prompt_parts)

    def _format_action(self, action: Action) -> str:
        """
        Format an action for display in prompt.

        Args:
            action: Action object

        Returns:
            Formatted action string
        """
        if action.action_type == 'MOUSE_CLICK':
            return f"MOUSE_CLICK at ({action.x_norm:.3f}, {action.y_norm:.3f})"

        elif action.action_type == 'MOUSE_DOUBLE_CLICK':
            return f"MOUSE_DOUBLE_CLICK at ({action.x_norm:.3f}, {action.y_norm:.3f})"

        elif action.action_type == 'KEYBOARD_TYPE':
            text = action.text or ''
            # Truncate long text
            if len(text) > 50:
                text = text[:47] + '...'
            return f'KEYBOARD_TYPE: "{text}"'

        elif action.action_type == 'KEYBOARD_SHORTCUT':
            return f'KEYBOARD_SHORTCUT: {action.shortcut}'

        elif action.action_type == 'NO_ACTION':
            return 'NO_ACTION'

        else:
            return f'{action.action_type}'

    def build_target(self, action: Action) -> str:
        """
        Build target JSON string for the action.

        Args:
            action: Action object

        Returns:
            JSON string representing the action
        """
        import json

        if action.action_type == 'MOUSE_CLICK':
            target = {
                "action_type": "MOUSE_CLICK",
                "parameters": {
                    "x": round(action.x_norm, 4),
                    "y": round(action.y_norm, 4),
                    "button": action.button or "left"
                }
            }

        elif action.action_type == 'MOUSE_DOUBLE_CLICK':
            target = {
                "action_type": "MOUSE_DOUBLE_CLICK",
                "parameters": {
                    "x": round(action.x_norm, 4),
                    "y": round(action.y_norm, 4),
                    "button": action.button or "left"
                }
            }

        elif action.action_type == 'KEYBOARD_TYPE':
            target = {
                "action_type": "KEYBOARD_TYPE",
                "parameters": {
                    "text": action.text or ""
                }
            }

        elif action.action_type == 'KEYBOARD_SHORTCUT':
            target = {
                "action_type": "KEYBOARD_SHORTCUT",
                "parameters": {
                    "shortcut": action.shortcut or ""
                }
            }

        elif action.action_type == 'NO_ACTION':
            target = {
                "action_type": "NO_ACTION",
                "parameters": {}
            }

        else:
            target = {
                "action_type": action.action_type,
                "parameters": {}
            }

        return json.dumps(target)


def create_train_val_test_splits(
    events: List[ParsedEvent],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    temporal_split: bool = True
) -> Dict[str, List[ParsedEvent]]:
    """
    Create train/val/test splits.

    Args:
        events: List of parsed events (should be sorted by timestamp)
        train_ratio: Fraction for training set
        val_ratio: Fraction for validation set
        test_ratio: Fraction for test set
        temporal_split: If True, split by time (recommended for sequential data)

    Returns:
        Dictionary with 'train', 'val', 'test' keys
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    n = len(events)

    if temporal_split:
        # Split by time (earlier events for training, later for test)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        splits = {
            'train': events[:train_end],
            'val': events[train_end:val_end],
            'test': events[val_end:]
        }
    else:
        # Random split (not recommended for sequential data)
        import random
        indices = list(range(n))
        random.shuffle(indices)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]

        splits = {
            'train': [events[i] for i in sorted(train_indices)],
            'val': [events[i] for i in sorted(val_indices)],
            'test': [events[i] for i in sorted(test_indices)]
        }

    return splits


def get_split_statistics(splits: Dict[str, List[ParsedEvent]]) -> Dict:
    """
    Get statistics about train/val/test splits.

    Args:
        splits: Dictionary with 'train', 'val', 'test' keys

    Returns:
        Dictionary with statistics
    """
    stats = {}

    for split_name, events in splits.items():
        if not events:
            stats[split_name] = {'count': 0}
            continue

        action_types = {}
        for event in events:
            action_type = event.action.action_type
            action_types[action_type] = action_types.get(action_type, 0) + 1

        stats[split_name] = {
            'count': len(events),
            'action_types': action_types,
            'time_range_ms': (
                events[0].action.timestamp,
                events[-1].action.timestamp
            ) if events else (0, 0)
        }

    return stats
