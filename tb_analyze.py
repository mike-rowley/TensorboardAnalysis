#!/usr/bin/env python3
"""
tb_analyze.py - Automatic TensorBoard Checkpoint Recommender

Analyzes TensorBoard training logs to identify the best epochs for testing.
Works with any training framework that logs epoch-level loss metrics.

Usage:
    python tb_analyze.py /path/to/tensorboard/logs
    python tb_analyze.py /path/to/tensorboard/logs --json
    python tb_analyze.py /path/to/tensorboard/logs --output report.txt
    python tb_analyze.py --scan /parent/dir/of/logs

Author: Generated for OpenClaw workspace
License: MIT
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
from tbparse import SummaryReader
from tabulate import tabulate


# =============================================================================
# Core Analysis Functions
# =============================================================================

def load_tensorboard_data(log_dir: Path) -> pd.DataFrame | None:
    """Load scalar data from TensorBoard event files."""
    try:
        reader = SummaryReader(str(log_dir))
        df = reader.scalars
        if df is None or len(df) == 0:
            return None
        return df
    except Exception as e:
        print(f"❌ Error reading {log_dir}: {e}", file=sys.stderr)
        return None


def find_loss_tag(df: pd.DataFrame) -> str | None:
    """Find the best loss tag to analyze (prefer epoch-level)."""
    priority_tags = [
        'loss/epoch',
        'epoch_loss',
        'validation/loss',
        'val_loss',
        'eval_loss',
        'loss',
    ]
    
    available_tags = df['tag'].unique()
    
    for tag in priority_tags:
        if tag in available_tags:
            return tag
    
    # Fallback: any tag containing 'loss'
    loss_tags = [t for t in available_tags if 'loss' in t.lower()]
    if loss_tags:
        return loss_tags[0]
    
    return None


def analyze_run(df: pd.DataFrame, log_dir: Path) -> dict | None:
    """Analyze a single training run and return structured results."""
    loss_tag = find_loss_tag(df)
    
    if loss_tag is None:
        print(f"⚠️  No loss tag found in {log_dir}", file=sys.stderr)
        return None
    
    # Extract loss data
    loss_df = df[df['tag'] == loss_tag].copy()
    
    # Check if this is epoch-level (steps should be 1, 2, 3, ...) or step-level
    is_epoch_level = loss_df['step'].max() <= loss_df['step'].count() * 2
    
    if not is_epoch_level:
        # Convert steps to approximate epochs (assume 1 epoch per N steps)
        total_steps = loss_df['step'].max()
        # Common: steps per epoch varies, but we'll use step as proxy
        print(f"ℹ️  Using step-level data (not epoch-level) for {log_dir.name}")
    
    loss_df = loss_df.sort_values('step').reset_index(drop=True)
    
    # Core metrics
    best_idx = loss_df['value'].idxmin()
    best_row = loss_df.loc[best_idx]
    
    # Top 5 best epochs/steps
    top5 = loss_df.nsmallest(5, 'value')
    
    # Epochs within 5% of best
    threshold = best_row['value'] * 1.05
    within_5pct = loss_df[loss_df['value'] <= threshold]
    
    # Stability metrics
    std_dev = loss_df['value'].std()
    loss_range = loss_df['value'].max() - loss_df['value'].min()
    mean_loss = loss_df['value'].mean()
    
    # Trend analysis: is loss still decreasing at the end?
    last_5 = loss_df.tail(5)['value']
    first_5 = loss_df.head(5)['value']
    trend = "decreasing" if last_5.mean() < first_5.mean() else "increasing_or_plateau"
    
    # Check for overfitting (if validation loss exists)
    val_loss_tag = None
    for tag in ['validation/loss', 'val_loss', 'eval_loss']:
        if tag in df['tag'].unique():
            val_loss_tag = tag
            break
    
    overfitting_detected = False
    if val_loss_tag:
        val_df = df[df['tag'] == val_loss_tag].sort_values('step')
        if len(val_df) >= 10:
            # Check if val loss increased significantly in last 20%
            recent_val = val_df.tail(len(val_df) // 5)['value'].mean()
            min_val = val_df['value'].min()
            if recent_val > min_val * 1.1:
                overfitting_detected = True
    
    return {
        'log_dir': str(log_dir),
        'log_name': log_dir.name,
        'loss_tag': loss_tag,
        'is_epoch_level': bool(is_epoch_level),
        'total_iterations': len(loss_df),
        'best_iteration': int(best_row['step']),
        'best_loss': float(best_row['value']),
        'mean_loss': float(mean_loss),
        'top_5': [{'iteration': int(r['step']), 'loss': float(r['value'])} 
                  for _, r in top5.iterrows()],
        'within_5_pct': [{'iteration': int(r['step']), 'loss': float(r['value'])} 
                         for _, r in within_5pct.iterrows()],
        'stability': {
            'std_dev': float(std_dev),
            'range': float(loss_range),
            'coeff_var': float(std_dev / mean_loss) if mean_loss > 0 else 0
        },
        'trend': trend,
        'overfitting_detected': bool(overfitting_detected),
        'analyzed_at': datetime.now().isoformat()
    }


def generate_text_report(result: dict, verbose: bool = True) -> str:
    """Generate a human-readable text report."""
    lines = []
    
    iter_label = "Epoch" if result['is_epoch_level'] else "Step"
    
    lines.append("=" * 60)
    lines.append(f"🏆 BEST {iter_label.upper()}: {result['best_iteration']} "
                 f"(loss = {result['best_loss']:.6f})")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"📁 Log directory: {result['log_dir']}")
    lines.append(f"📊 Loss tag analyzed: {result['loss_tag']}")
    lines.append(f"📈 Total {iter_label}s: {result['total_iterations']}")
    lines.append("")
    
    # Top 5 table
    lines.append("📋 TOP 5 EPOCHS/STEPS:")
    table_data = [[i+1, row['iteration'], f"{row['loss']:.6f}"] 
                  for i, row in enumerate(result['top_5'])]
    lines.append(tabulate(table_data, 
                          headers=['#', iter_label, 'Loss'], 
                          tablefmt='rounded_grid'))
    lines.append("")
    
    # Within 5% section
    if len(result['within_5_pct']) <= 10:
        lines.append(f"✅ {iter_label.upper()}S WITHIN 5% OF BEST "
                     f"({len(result['within_5_pct'])} found):")
        for row in result['within_5_pct']:
            lines.append(f"   {iter_label} {row['iteration']}: {row['loss']:.6f}")
    else:
        lines.append(f"✅ {len(result['within_5_pct'])} {iter_label.upper()}S "
                     f"WITHIN 5% OF BEST (showing first 10):")
        for row in result['within_5_pct'][:10]:
            lines.append(f"   {iter_label} {row['iteration']}: {row['loss']:.6f}")
    lines.append("")
    
    # Stability metrics
    lines.append("📊 STABILITY METRICS:")
    lines.append(f"   Standard Deviation: {result['stability']['std_dev']:.6f}")
    lines.append(f"   Loss Range:         {result['stability']['range']:.6f}")
    lines.append(f"   Coeff. of Var:      {result['stability']['coeff_var']:.4f}")
    lines.append("")
    
    # Trend and warnings
    lines.append("📈 TREND ANALYSIS:")
    lines.append(f"   End trend: {result['trend']}")
    
    if result['overfitting_detected']:
        lines.append("   ⚠️  OVERFITTING DETECTED - validation loss increased near end")
    
    if result['trend'] == 'increasing_or_plateau':
        lines.append("   ℹ️  Loss plateaued or increased - consider earlier epochs")
    
    lines.append("")
    
    # Recommendations
    lines.append("💡 RECOMMENDATIONS:")
    
    top5 = result['top_5']
    if len(top5) >= 3:
        lines.append(f"   1. Test {iter_label} {top5[0]['iteration']} first (best loss)")
        lines.append(f"   2. Test {iter_label} {top5[1]['iteration']} as backup")
        lines.append(f"   3. Consider {iter_label} {top5[2]['iteration']} for early checkpoint")
    
    if result['stability']['coeff_var'] > 0.1:
        lines.append("   ⚠️  High variance - training was noisy, test multiple epochs")
    
    if result['stability']['coeff_var'] < 0.03:
        lines.append("   ✅ Low variance - training was stable, best epoch is reliable")
    
    lines.append("")
    lines.append(f"Generated: {result['analyzed_at']}")
    
    return "\n".join(lines)


def generate_json_report(result: dict) -> str:
    """Generate JSON output for piping to other tools."""
    return json.dumps(result, indent=2)


# =============================================================================
# Multi-Run Comparison
# =============================================================================

def compare_runs(results: list[dict]) -> str:
    """Generate a comparison report for multiple training runs."""
    if len(results) < 2:
        return "Need at least 2 runs to compare."
    
    lines = []
    lines.append("=" * 70)
    lines.append("🔄 MULTI-RUN COMPARISON")
    lines.append("=" * 70)
    lines.append("")
    
    # Summary table
    table_data = []
    for r in sorted(results, key=lambda x: x['best_loss']):
        table_data.append([
            r['log_name'],
            r['best_iteration'],
            f"{r['best_loss']:.6f}",
            f"{r['stability']['std_dev']:.6f}",
            len(r['within_5_pct'])
        ])
    
    lines.append(tabulate(table_data,
                          headers=['Run', 'Best Iter', 'Best Loss', 
                                   'Std Dev', 'Good Epochs'],
                          tablefmt='rounded_grid'))
    lines.append("")
    
    # Find winner
    winner = min(results, key=lambda x: x['best_loss'])
    most_stable = min(results, key=lambda x: x['stability']['std_dev'])
    
    lines.append("🏆 BEST LOSS:")
    lines.append(f"   {winner['log_name']} - Epoch {winner['best_iteration']} "
                 f"({winner['best_loss']:.6f})")
    lines.append("")
    
    lines.append("📊 MOST STABLE:")
    lines.append(f"   {most_stable['log_name']} - Std Dev {most_stable['stability']['std_dev']:.6f}")
    lines.append("")
    
    # Loss comparison
    losses = [r['best_loss'] for r in results]
    loss_diff = max(losses) - min(losses)
    loss_diff_pct = (loss_diff / min(losses)) * 100 if min(losses) > 0 else 0
    
    lines.append(f"📈 LOSS SPREAD:")
    lines.append(f"   Difference: {loss_diff:.6f} ({loss_diff_pct:.2f}%)")
    
    if loss_diff_pct < 5:
        lines.append("   ✅ All runs achieved similar performance")
    elif loss_diff_pct < 10:
        lines.append("   ℹ️  Moderate difference - worth investigating")
    else:
        lines.append("   ⚠️  Significant difference - check hyperparameters")
    
    lines.append("")
    
    return "\n".join(lines)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Analyze TensorBoard logs to find best checkpoints',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tb_analyze.py /path/to/logs
  python tb_analyze.py /path/to/logs --json
  python tb_analyze.py /path/to/logs --output report.txt
  python tb_analyze.py --scan /parent/dir/  # Auto-find all log dirs
  python tb_analyze.py dir1 dir2 dir3 --compare
        """
    )
    
    parser.add_argument('log_dirs', nargs='*', type=Path,
                        help='Path(s) to TensorBoard log directory')
    parser.add_argument('--scan', type=Path, metavar='DIR',
                        help='Auto-discover all TB log dirs under this directory')
    parser.add_argument('--json', action='store_true',
                        help='Output as JSON (for piping to other tools)')
    parser.add_argument('--output', type=Path, metavar='FILE',
                        help='Save report to file instead of stdout')
    parser.add_argument('--compare', action='store_true',
                        help='Compare multiple runs (when multiple dirs provided)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress info messages')
    
    args = parser.parse_args()
    
    # Auto-discover mode
    if args.scan:
        log_dirs = list(args.scan.glob('**/events.out.tfevents.*'))
        if not log_dirs:
            print(f"❌ No TensorBoard logs found under {args.scan}", file=sys.stderr)
            sys.exit(1)
        # Get parent directories
        log_dirs = [p.parent for p in log_dirs]
        if not args.quiet:
            print(f"🔍 Found {len(log_dirs)} log directories")
    
    elif args.log_dirs:
        log_dirs = args.log_dirs
    else:
        parser.print_help()
        sys.exit(1)
    
    # Analyze each run
    results = []
    for log_dir in log_dirs:
        if not log_dir.exists():
            print(f"❌ Directory not found: {log_dir}", file=sys.stderr)
            continue
        
        if not args.quiet:
            print(f"📊 Analyzing {log_dir}...")
        
        df = load_tensorboard_data(log_dir)
        if df is None:
            continue
        
        result = analyze_run(df, log_dir)
        if result:
            results.append(result)
    
    if not results:
        print("❌ No valid TensorBoard logs analyzed", file=sys.stderr)
        sys.exit(1)
    
    # Generate output
    if args.compare and len(results) > 1:
        output = compare_runs(results)
        for r in results:
            output += "\n\n" + generate_text_report(r, verbose=True)
    elif args.json:
        output = json.dumps(results if len(results) > 1 else results[0], indent=2)
    else:
        if len(results) == 1:
            output = generate_text_report(results[0])
        else:
            output = compare_runs(results)
    
    # Write output
    if args.output:
        args.output.write_text(output)
        if not args.quiet:
            print(f"💾 Report saved to {args.output}")
    else:
        print(output)


if __name__ == '__main__':
    main()
