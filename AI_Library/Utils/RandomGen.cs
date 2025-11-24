using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Utils
{
	public class RandomGen
	{
		private static Random rand = new Random();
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
        public static (List<Value>, Value) GetKaimingInit(int input_shape)
        {
            List<Value> w = new List<Value>();
            double scale = Math.Sqrt(2.0 / input_shape);

            for (int i = 0; i < input_shape; i++)
            {
                double r = (rand.NextDouble() * 2 - 1) * scale;
                w.Add(new Value(r, _label: "w"));
            }
            Value b = 0.0; b.label = "b";
            return (w, b);
        }

    }
}
