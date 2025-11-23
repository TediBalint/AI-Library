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
			gamma = new List<Value>(featureCount);
			beta = new List<Value>(featureCount);
			for (int i = 0; i < featureCount; i++)
			{
				gamma.Add(new Value(1.0)); 
				beta.Add(new Value(0.0));
			}
		}

		public List<Value> Forward(List<Value> x)
		{
			int n = x.Count;

			double mean = 0.0;
			foreach (Value val in x) mean += val.data;
			mean /= n;

			double variance = 0.0;
			for (int i = 0; i < n; i++)
			{
				double diff = x[i].data - mean;
				variance += diff * diff;
			}
			variance /= n;

			List<Value> output = new List<Value>(n);
			double sqrtVar = Math.Sqrt(variance + eps);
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
			// Return both gamma and beta as parameters
			List<Value> parameters = new List<Value>(gamma.Count + beta.Count);
			for (int i = 0; i < gamma.Count; i++) parameters.Add(gamma[i]);
			for (int i = 0; i < beta.Count; i++) parameters.Add(beta[i]);
			return parameters;
		}
	}
}
