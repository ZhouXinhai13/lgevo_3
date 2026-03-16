"""
Pre-compute structural importance scores for all entities across all timestamps.
This offline computation ensures O(1) lookup during training, avoiding computational bottlenecks.

Usage:
    python src/precompute_structural_scores.py --dataset ICEWS14
"""

import numpy as np
import pickle
import argparse
import os
import sys
from collections import defaultdict
from tqdm import tqdm

sys.path.append("..")
from rgcn import utils


def compute_structural_scores(train_list, num_entities, num_timestamps):
    """
    Pre-compute structural importance scores for all entities at all timestamps.
    
    Args:
        train_list: List of snapshots, each containing triples [head, rel, tail]
        num_entities: Total number of entities
        num_timestamps: Total number of timestamps
    
    Returns:
        structural_scores: Dict[timestamp][entity] -> importance score
    """
    print("Computing structural importance scores...")
    structural_scores = defaultdict(lambda: defaultdict(float))
    
    for time_idx in tqdm(range(num_timestamps), desc="Processing timestamps"):
        if time_idx >= len(train_list):
            continue
            
        snapshot = train_list[time_idx]
        
        # Build adjacency information for this timestamp
        entity_degree = defaultdict(int)
        entity_relations = defaultdict(set)
        entity_neighbors = defaultdict(set)
        
        for triple in snapshot:
            head, rel, tail = triple[0], triple[1], triple[2]
            
            # Degree
            entity_degree[head] += 1
            entity_degree[tail] += 1
            
            # Relations
            entity_relations[head].add(rel)
            entity_relations[tail].add(rel)
            
            # Neighbors
            entity_neighbors[head].add(tail)
            entity_neighbors[tail].add(head)
        
        # Compute previous timestamp info for structural change
        prev_degree = defaultdict(int)
        if time_idx > 0 and time_idx - 1 < len(train_list):
            prev_snapshot = train_list[time_idx - 1]
            for triple in prev_snapshot:
                head, tail = triple[0], triple[2]
                prev_degree[head] += 1
                prev_degree[tail] += 1
        
        # Compute importance for each entity
        for entity in range(num_entities):
            if entity not in entity_degree:
                structural_scores[time_idx][entity] = 0.0
                continue
            
            # 1. Centrality (degree-based)
            degree = entity_degree[entity]
            
            # 2. Structural change (degree change from previous timestamp)
            if time_idx > 0:
                prev_deg = prev_degree.get(entity, 0)
                if prev_deg > 0:
                    structural_change = abs(degree - prev_deg) / (prev_deg + 1e-6)
                else:
                    structural_change = degree  # New entity = high importance
            else:
                structural_change = degree
            
            # 3. Relation diversity
            relation_diversity = len(entity_relations[entity])
            
            # Combined importance score
            importance = (
                0.4 * degree +
                0.3 * structural_change +
                0.3 * relation_diversity
            )
            
            structural_scores[time_idx][entity] = importance
    
    # Convert defaultdict to regular dict for serialization
    structural_scores = {
        t: dict(entities) for t, entities in structural_scores.items()
    }
    
    return structural_scores


def main():
    parser = argparse.ArgumentParser(description='Pre-compute structural importance scores')
    parser.add_argument('--dataset', type=str, default='ICEWS14',
                        help='Dataset name (ICEWS14, ICEWS18, GDELT)')
    args = parser.parse_args()
    
    # Load data using the same method as main.py
    print(f"Loading data for {args.dataset}...")
    data = utils.load_data(args.dataset)
    train_list = utils.split_by_time(data.train)
    
    num_entities = data.num_nodes
    num_relations = data.num_rels
    num_timestamps = len(train_list)
    
    print(f"Dataset: {args.dataset}")
    print(f"Entities: {num_entities}")
    print(f"Relations: {num_relations}")
    print(f"Training timestamps: {num_timestamps}")
    
    # Compute structural scores
    structural_scores = compute_structural_scores(train_list, num_entities, num_timestamps)
    
    # Save to file
    data_path = f'data/{args.dataset}'
    output_path = os.path.join(data_path, 'structural_scores.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(structural_scores, f)
    
    print(f"\n✓ Structural scores saved to: {output_path}")
    print(f"  Total timestamps: {len(structural_scores)}")
    print(f"  Average entities per timestamp: {np.mean([len(entities) for entities in structural_scores.values()]):.1f}")
    
    # Compute statistics
    all_scores = []
    for time_scores in structural_scores.values():
        all_scores.extend(time_scores.values())
    
    if all_scores:
        print(f"\nScore statistics:")
        print(f"  Min: {np.min(all_scores):.4f}")
        print(f"  Max: {np.max(all_scores):.4f}")
        print(f"  Mean: {np.mean(all_scores):.4f}")
        print(f"  Median: {np.median(all_scores):.4f}")


if __name__ == '__main__':
    main()
