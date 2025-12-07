using AI_Library.Machine_Learning.Neural_Networks.Engine;

namespace AI_Library.Utils
{
	public class RandomGen
	{
		public static Random rand = new Random();
		public static void SetSeed(int seed)
		{
			rand = new Random(seed);
		}
		public static double GetDoubleInRange(double start, double end)
		{
			if (start > end) (start, end) = (end, start);
			return start + rand.NextDouble() * (end - start);
		}
		public static List<Value> GetRandList(double start, double end, int features)
		{
			List<Value> output = new List<Value>();
			for (int i = 0; i < features; i++) output.Add(GetDoubleInRange(start, end));
			return output;
		}
        public static List<Value> GetRandList(List<double> start, List<double> end, int features)
        {
            List<Value> output = new List<Value>();
            for (int i = 0; i < features; i++) output.Add(GetDoubleInRange(start[i], end[i]));
            return output;
        }
        public static List<List<Value>> GetRandMat(double start, double end, int samples, int features)
		{
			List<List<Value>> output = new List<List<Value>>();
			for (int i = 0; i < samples; i++) output.Add(GetRandList(start, end, features));
			return output;
		}
        public static List<List<Value>> GetRandMat(List<double> start, List<double> end, int samples, int features)
        {
            List<List<Value>> output = new List<List<Value>>();
            for (int i = 0; i < samples; i++)  output.Add(GetRandList(start, end, features));
            return output;
        }
		public static List<int> GenRandIdxs(int max, int size, int min =0)
		{
			List<int> output = new List<int>(size);
			for (int i = 0; i < size; i++) output.Add(rand.Next(min, max));
			return output;
		}
        public static void Shuffle<XType, yType>(List<XType> X, List<yType> y, int? random_state = null)
		{
			if(random_state != null) SetSeed(random_state.Value);
			for (int i = X.Count - 1; i > 0; i--)
			{
				int j = Random.Shared.Next(i + 1);
				(X[i], X[j]) = (X[j], X[i]);
				(y[i], y[j]) = (y[j], y[i]);
			}

		}
    }
}
