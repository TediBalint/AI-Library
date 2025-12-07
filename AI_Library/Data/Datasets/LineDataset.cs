using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;

namespace AI_Library.Data.Datasets
{
	public class LineDataset : Dataset
	{
		public LineDataset(int samples = 100, double startX=-5.0, double endX=5.0, double m=1, double b=1, int random_state=42) 
		: base(RandomGen.GetRandMat(startX, endX, samples, 1), x => GenFunc(x, m, b))
		{ 
		}
		private static Value GenFunc(List<Value> x, double m, double b)
		{
			return new Value(m * x[0].data + b);
		}
		
	}
}
