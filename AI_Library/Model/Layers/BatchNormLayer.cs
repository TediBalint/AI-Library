using AI_Library.Model.Engine;

namespace AI_Library.Model.Layers
{
	public class BatchNormLayer : ILayer
	{
		private List<Value> gamma;
		private List<Value> beta;
		private double eps = 1e-5;

		public BatchNormLayer(int featureCount)
		{
			gamma = Enumerable.Repeat(new Value(1.0), featureCount).ToList();
			beta = Enumerable.Repeat(new Value(0.0), featureCount).ToList();
		}

		public List<Value> Forward(List<Value> x)
		{
			int n = x.Count;

			// Compute mean
			double mean = 0.0;
			for (int i = 0; i < n; i++)
			{
				mean += x[i].data;
			}
			mean /= n;

			// Compute variance
			double var = 0.0;
			for (int i = 0; i < n; i++)
			{
				double diff = x[i].data - mean;
				var += diff * diff;
			}
			var /= n;

			List<Value> output = new List<Value>(n);
			double sqrtVar = Math.Sqrt(var + eps);
			for (int i = 0; i < n; i++)
			{
				Value normalized = (x[i] - mean) / sqrtVar;
				Value scaledShifted = gamma[i] * normalized + beta[i];
				output.Add(scaledShifted);
			}

			return output;
		}
		public List<Value> Parameters()
		{
			List<Value> parameters = [.. gamma, .. beta];
			return parameters;
		}
	}
	
}
