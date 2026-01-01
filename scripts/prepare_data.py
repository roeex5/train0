"""
Data preparation script.

NOTE: This script is currently NOT used by the training pipeline (scripts/train.py).
Training creates splits on-the-fly using the same split functions from sequence_builder.py.

This script is useful for:
- Data exploration and statistics
- Quick inspection of dataset properties
- Optionally saving splits to pickle (--save_splits), though training doesn't load these

Parses events, creates splits, and optionally caches processed data.
"""

import argparse
from pathlib import Path
import pickle

from src.data.parser import EventParser
from src.data.sequence_builder import create_train_val_test_splits, get_split_statistics


def main():
    parser = argparse.ArgumentParser(description='Prepare computer use agent training data')
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/Yaniv1_session_2025-12-31T10-26-33',
        help='Path to directory with event JSON and JPG files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/prepared_data',
        help='Directory to save prepared data'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.8,
        help='Training set ratio'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.1,
        help='Validation set ratio'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.1,
        help='Test set ratio'
    )
    parser.add_argument(
        '--save_splits',
        action='store_true',
        help='Save train/val/test splits to pickle files'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Data Preparation Script")
    print("=" * 80)

    # Resolve paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nData directory: {data_dir}")
    print(f"Output directory: {output_dir}")

    # Parse events
    print("\n" + "=" * 80)
    print("Step 1: Parsing Events")
    print("=" * 80)

    event_parser = EventParser(str(data_dir))
    events = event_parser.parse_all_events()

    print(f"\n✓ Parsed {len(events)} events")

    # Get statistics
    print("\n" + "=" * 80)
    print("Step 2: Dataset Statistics")
    print("=" * 80)

    stats = event_parser.get_event_statistics(events)

    print(f"\nSession information:")
    print(f"  Session ID: {stats['session_id']}")
    print(f"  Machine ID: {stats['machine_id']}")
    print(f"  Duration: {stats['total_duration_hours']:.2f} hours")
    print(f"  Average event spacing: {stats['avg_event_spacing_ms']/1000:.1f} seconds")

    print(f"\nAction type distribution:")
    for action_type, count in stats['action_types'].items():
        percentage = (count / stats['total_events']) * 100
        print(f"  {action_type}: {count} ({percentage:.1f}%)")

    # Create splits
    print("\n" + "=" * 80)
    print("Step 3: Creating Train/Val/Test Splits")
    print("=" * 80)

    splits = create_train_val_test_splits(
        events,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        temporal_split=True
    )

    split_stats = get_split_statistics(splits)

    print(f"\nSplit sizes:")
    for split_name, stats in split_stats.items():
        print(f"  {split_name.capitalize()}: {stats['count']} events")

    print(f"\nSplit details:")
    for split_name, stats in split_stats.items():
        print(f"\n{split_name.capitalize()}:")
        time_start, time_end = stats['time_range_ms']
        print(f"  Time range: {time_start}ms - {time_end}ms ({(time_end-time_start)/3600000:.2f} hours)")
        print(f"  Action types:")
        for action_type, count in stats['action_types'].items():
            percentage = (count / stats['count']) * 100 if stats['count'] > 0 else 0
            print(f"    {action_type}: {count} ({percentage:.1f}%)")

    # Save splits if requested
    if args.save_splits:
        print("\n" + "=" * 80)
        print("Step 4: Saving Splits")
        print("=" * 80)

        for split_name, split_events in splits.items():
            output_file = output_dir / f"{split_name}_events.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(split_events, f)
            print(f"  Saved {split_name} split to {output_file}")

        print(f"\n✓ Saved splits to {output_dir}")

    # Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)

    print(f"\nTotal events: {len(events)}")
    print(f"Train: {len(splits['train'])} ({args.train_ratio*100:.0f}%)")
    print(f"Val:   {len(splits['val'])} ({args.val_ratio*100:.0f}%)")
    print(f"Test:  {len(splits['test'])} ({args.test_ratio*100:.0f}%)")

    print("\n✓ Data preparation completed successfully!")

    if not args.save_splits:
        print("\nNote: Use --save_splits to save train/val/test splits to disk")

    return 0


if __name__ == '__main__':
    sys.exit(main())
