using AI_Library.Machine_Learning.Neural_Networks.Engine;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
	public class LayerNorm : ILayer
	{
		private List<Value> gamma;
		private List<Value> beta;
		private double eps = 1e-3;

		public LayerNorm(int featureCount)
		{
			gamma = new List<Value>(featureCount);
			beta = new List<Value>(featureCount);
			for (int i = 0; i < featureCount; i++) 
			{
				gamma.Add(1.0);
				beta.Add(0.0);
			}
        }

        public List<Value> Forward(List<Value> x)
		{
			int n = x.Count;

			Value mean = 0.0;
			for (int i = 0; i < n; i++) mean += x[i].data;
			mean /= n;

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
