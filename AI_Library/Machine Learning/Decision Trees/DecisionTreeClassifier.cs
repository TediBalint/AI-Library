using AI_Library.Utils;

namespace AI_Library.Machine_Learning.Decision_Trees
{
	public class DecisionTreeClassifier
	{
		private int max_depth;
		private int min_samples_leaf;
		private double min_information_gain;
		private double amount_to_say;
		private SplittingStrategy splitting_strategy;

		public DecisionTreeClassifier(int _max_depth, int _min_samples_leaf, double _min_information_gain,
			SplittingStrategy _splitting_strategy = SplittingStrategy.sqrt, double _amount_of_say = 0)
		{
			max_depth = _max_depth;
			min_samples_leaf = _min_samples_leaf;
			min_information_gain = _min_information_gain;
			amount_to_say = _amount_of_say;
		}
		private double entropy(List<double> class_probabilities)
		{
			double output = 0;
			foreach (double p in class_probabilities) if (p > 0) output -= p * Math.Log2(p);
			return output;
		}
		private List<double> class_probs(List<int> labels)
		{
			int total_count = labels.Count;
			List<double> output = [.. Enumerable.Repeat(0, labels.Max())];
			foreach (int label in labels) output[label]++;
			for (int i = 0; i < output.Count; i++) output[i] /= total_count;
			return output;
		}
		private double data_entropy(List<int> labels)
		{
			return entropy(class_probs(labels));
		}
		private double partition_entropy(List<List<int>> subsets)
		{
			int total_count = subsets.Sum(x => x.Count);
			double output = 0;
			foreach (List<int> item in subsets) output += data_entropy(item) * item.Count / total_count;
			return output;			
		}
		private (List<List<double>>, List<int>, List<List<double>>, List<int>) split(List<List<double>> X_data, List<int> y_data, int feature_idx, double feature_val) 
		{
			List<List<double>> X_output1 = new List<List<double>>();
			List<List<double>> X_output2 = new List<List<double>>();
			List<int> y_output1 = new List<int>();
			List<int> y_output2 = new List<int>();
			for (int i = 0; i < X_data.Count; i++) 
			{
				if (X_data[i][feature_idx] < feature_val)
				{
					X_output1.Add(X_data[i]);
					y_output1.Add(y_data[i]);
				}
				else
				{
					X_output2.Add(X_data[i]);
					y_output2.Add(y_data[i]);
				}
			}
			return (X_output1, y_output1, X_output2, y_output2);
		}
		private List<int> select_feature_to_use(List<List<double>> data)
		{
			int feature_count = data[0].Count;
			switch (splitting_strategy)
			{
				case SplittingStrategy.sqrt:
					return RandomGen.GenRandIdxs(feature_count, (int)Math.Sqrt(feature_count));
				case SplittingStrategy.log:
					return RandomGen.GenRandIdxs(feature_count, (int)Math.Log2(feature_count));
				default:
					throw new Exception($"No unkown SplittingStrategy {splitting_strategy} in decisiontree");
			}
		}
		private (double, double, int, double, double) find_best_split(List<List<double>> X_data, List<int> y_data)
		{
			double min_part_entropy = 1e9;
			List<int> feature_idx_to_use = select_feature_to_use(X_data);
			foreach (int idx in feature_idx_to_use)
			{
				List<double> feature_vals = get_percentiles(X_data, idx);
				foreach (double feature_val in feature_vals)
				{
					(List<List<double>> X_group1, List<int> y_group1, List<List<double>> X_group2, List<int> y_group2) = split(X_data, y_data, idx, feature_val);
					double part_entropy = partition_entropy([y_group1, y_group2]);
					
				}
			}
			return (0, 0, 0, 0, 0);
		}
		private List<double> get_percentiles(List<List<double>> data, int feature_idx)
		{
			int length = data.Count;
			List<double> percentiles = [0.25, 0.50, 0.75];
			List<List<double>> ordered = data.OrderBy(x => x[feature_idx]).ToList();
			List<double> output = new List<double>(percentiles.Count);
			foreach (double percentile in percentiles) output.Add(ordered[(int)(length * percentile)][feature_idx]);
			return output;
		}
	}
	public enum SplittingStrategy
	{
		sqrt,
		log
	}
}
