
import json
import argparse
from pathlib import Path
from typing import Dict, List


def load_results(filepath: str) -> List[dict]:
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        return data.get('all_results', data.get('results', []))
    else:
        return []


def compute_aggregate_metrics(results: List[dict], method_name: str = None) -> dict:
    if not results:
        return {}
    
    method = method_name or results[0].get('method', 'unknown')
    n_runs = len(results)
    
    acc_lists: Dict[str, List[float]] = {}
    bwt_values = []
    forgetting_per_task_lists: Dict[str, List[float]] = {}
    avg_forgetting_values = []
    avg_acc_values = []
    
    r_matrices = []
    
    for run in results:
        # Accuracy
        for task, acc in run.get('accuracy', {}).items():
            if task not in acc_lists:
                acc_lists[task] = []
            acc_lists[task].append(acc)
        
        # BWT
        if 'bwt' in run:
            bwt_values.append(run['bwt'])
        
        # Forgetting per task
        for task, fg in run.get('forgetting', {}).items():
            if task not in forgetting_per_task_lists:
                forgetting_per_task_lists[task] = []
            forgetting_per_task_lists[task].append(fg)
        
        # Avg forgetting
        if 'avg_forgetting' in run:
            avg_forgetting_values.append(run['avg_forgetting'])
        
        # Avg accuracy
        if 'avg_acc' in run:
            avg_acc_values.append(run['avg_acc'])
        
        # R_matrix
        if 'R_matrix' in run:
            r_matrices.append(run['R_matrix'])
    
    def mean_std(values: List[float]) -> dict:
        if not values:
            return {'mean': None, 'std': None}
        mean = sum(values) / len(values)
        std = (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5
        return {'mean': round(mean, 3), 'std': round(std, 3)}
    
    # Per-task accuracy
    accuracy_stats = {task: mean_std(accs) for task, accs in acc_lists.items()}
    
    # Per-task forgetting
    forgetting_stats = {task: mean_std(fgs) for task, fgs in forgetting_per_task_lists.items()}
    
    # Aggregate metrics
    bwt_stats = mean_std(bwt_values)
    avg_forgetting_stats = mean_std(avg_forgetting_values)
    avg_acc_stats = mean_std(avg_acc_values)
    
    # Mean R_matrix
    mean_r_matrix = None
    if r_matrices:
        n_tasks = len(r_matrices[0])
        mean_r_matrix = [[0.0] * n_tasks for _ in range(n_tasks)]
        for matrix in r_matrices:
            for i in range(n_tasks):
                for j in range(n_tasks):
                    if matrix[i][j] is not None:
                        mean_r_matrix[i][j] += matrix[i][j]
        for i in range(n_tasks):
            for j in range(n_tasks):
                mean_r_matrix[i][j] = round(mean_r_matrix[i][j] / n_tasks, 3)
    
    raw_values = {
        'bwt_all': bwt_values,
        'avg_forgetting_all': avg_forgetting_values,
        'avg_acc_all': avg_acc_values,
    }
    
    return {
        'method': method,
        'n_runs': n_runs,
        
        'accuracy': accuracy_stats,
        'avg_accuracy': avg_acc_stats,
        
        'bwt': bwt_stats,
        'avg_forgetting': avg_forgetting_stats,
        
        'forgetting_per_task': forgetting_stats,
        
        'mean_R_matrix': mean_r_matrix,
        
        'raw_values': raw_values,
    }


def format_report(metrics: dict) -> str:
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"Continual Learning Metrics: {metrics['method']}")
    lines.append(f"Runs: {metrics['n_runs']}")
    lines.append(f"{'='*60}\n")
    
    # Accuracy
    lines.append("📊 Accuracy (mean ± std):")
    for task, stats in metrics['accuracy'].items():
        lines.append(f"  {task:20s}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    lines.append(f"  {'Average':20s}: {metrics['avg_accuracy']['mean']:.3f} ± {metrics['avg_accuracy']['std']:.3f}")
    lines.append("")
    
    # BWT
    lines.append(f"🔄 BWT (Backward Transfer):")
    lines.append(f"  Mean: {metrics['bwt']['mean']:.3f} ± {metrics['bwt']['std']:.3f}")
    lines.append(f"  (Отрицательное = forgetting, положительное = positive transfer)\n")
    
    # Forgetting
    lines.append("📉 Forgetting Measure (mean ± std):")
    for task, stats in metrics['forgetting_per_task'].items():
        lines.append(f"  {task:20s}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    lines.append(f"  {'Average':20s}: {metrics['avg_forgetting']['mean']:.3f} ± {metrics['avg_forgetting']['std']:.3f}")
    lines.append("")
    
    # R_matrix
    if metrics.get('mean_R_matrix'):
        lines.append("📋 Mean Accuracy Matrix (R):")
        task_names = list(metrics['accuracy'].keys())
        header = f"{'':15s}" + "".join(f"{task_names[j][:8]:>8s}" for j in range(len(task_names)))
        lines.append(header)
        for i, row in enumerate(metrics['mean_R_matrix']):
            task_name = task_names[i][:15]
            row_str = f"{task_name:15s}" + "".join(f"{v:>8.2f}" if v is not None else f"{'N/A':>8s}" for v in row)
            lines.append(row_str)
        lines.append("")
    
    # Raw values
    if 'raw_values' in metrics:
        lines.append("📈 Raw Values (all runs):")
        lines.append(f"  BWT:              {metrics['raw_values']['bwt_all']}")
        lines.append(f"  Avg Forgetting:   {metrics['raw_values']['avg_forgetting_all']}")
        lines.append(f"  Avg Accuracy:     {metrics['raw_values']['avg_acc_all']}")
        lines.append("")
    
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Анализ continual learning метрик')
    parser.add_argument('--results', type=str, required=True, 
                        help='Путь к JSON файлу с результатами')
    parser.add_argument('--output', type=str, default=None,
                        help='Путь для сохранения агрегированных метрик (JSON)')
    parser.add_argument('--method', type=str, default=None,
                        help='Имя метода (по умолчанию из результатов)')
    args = parser.parse_args()
    
    results = load_results(args.results)
    print(f"\nЗагружено {len(results)} запусков из {args.results}")
    
    metrics = compute_aggregate_metrics(results, args.method)
    
    report = format_report(metrics)
    print(report)
    
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        save_metrics = {k: v for k, v in metrics.items() if k != 'raw_values'}
        save_metrics['raw_values_summary'] = {
            'bwt_min': min(metrics['raw_values']['bwt_all']),
            'bwt_max': max(metrics['raw_values']['bwt_all']),
            'forgetting_min': min(metrics['raw_values']['avg_forgetting_all']),
            'forgetting_max': max(metrics['raw_values']['avg_forgetting_all']),
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_metrics, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Агрегированные метрики сохранены: {output_path}")


if __name__ == '__main__':
    main()
