using AI_Library.Model.Engine;

namespace AI_Library.Model.Layers
{
	public class LayerNorm : ILayer
	{
		private List<Value> gamma;
		private List<Value> beta;
		private double eps = 1e-3;

		public LayerNorm(int featureCount)
		{
            gamma = Enumerable.Range(0, featureCount)
                  .Select(_ => new Value(1.0))
                  .ToList();

            beta = Enumerable.Range(0, featureCount)
                             .Select(_ => new Value(0.0))
                             .ToList();

        }

        public List<Value> Forward(List<Value> x)
		{
			int n = x.Count;

			// Compute mean
			Value mean = 0.0;
			for (int i = 0; i < n; i++) mean += x[i].data;
			mean /= n;

			// Compute variance
			Value variance = 0.0;
			for (int i = 0; i < n; i++)
			{
				Value diff = x[i].data - mean;
				variance += diff * diff;
			}
			variance /= n;

			List<Value> output = new List<Value>(n);
			Value sqrtVar = (variance + eps) ^ (1/2);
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
